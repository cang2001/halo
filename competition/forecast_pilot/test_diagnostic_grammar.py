import json
import string
import unittest

import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast
from transformers.generation.logits_process import PrefixConstrainedLogitsProcessor

from competition.forecast_pilot.diagnostic_grammar import make_allowed_tokens, parse_expression


def _tokenizer():
    fragments = ['["', '","', 'r","', 'r",bad', '"]', "]]", "dd", "mar", "ket", "22]", "2]", "zs", "core"]
    vocab = {s: i for i, s in enumerate(dict.fromkeys(["<eos>", "<pad>", "<unk>", *string.printable, *fragments]))}
    backend = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    backend.decoder = ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>", unk_token="<unk>")


class TestDiagnosticGrammar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = _tokenizer()

    def _walk(self, parts, source=False):
        tokenizer = self.tokenizer
        allowed = make_allowed_tokens(tokenizer, 2, source)
        prefix = [tokenizer.pad_token_id, tokenizer.pad_token_id]
        for fragment in parts:
            options = allowed(0, torch.tensor(prefix))
            self.assertNotIn(tokenizer.eos_token_id, options)
            token = tokenizer.convert_tokens_to_ids(fragment)
            self.assertNotEqual(token, tokenizer.unk_token_id)
            self.assertIn(token, options, (fragment, tokenizer.decode(prefix[2:])))
            prefix.append(token)
        return allowed, prefix

    def test_joint_tokens_across_terminal_boundaries_and_eos(self):
        allowed, before = self._walk(['["', "a", "dd", '","'])
        self.assertNotIn(self.tokenizer.convert_tokens_to_ids('r",bad'), allowed(0, before))
        allowed, done = self._walk(['["', "a", "dd", '","', 'r","', "mar", "ket", '"]'])
        eos, pad = self.tokenizer.eos_token_id, self.tokenizer.pad_token_id
        self.assertEqual(self.tokenizer.decode(done[2:]), '["add","r","market"]')
        self.assertEqual(allowed(0, done), [eos])
        self.assertEqual(allowed(0, [*done, eos, pad]), [eos])
        with self.assertRaisesRegex(ValueError, "outside"):
            allowed(0, [*before, eos])
        with self.assertRaisesRegex(ValueError, "outside"):
            allowed(0, [*done, self.tokenizer.convert_tokens_to_ids("r")])

    def test_numeric_prefixes_and_partial_expressions(self):
        allowed, partial = self._walk('["lag","r",2')
        options = allowed(0, partial)
        for part in ("]", "2", "2]"):
            self.assertIn(self.tokenizer.convert_tokens_to_ids(part), options)
        for part in ("5", ",", " ", "22]", "<eos>"):
            self.assertNotIn(self.tokenizer.convert_tokens_to_ids(part), options)
        with self.assertRaises(ValueError):
            parse_expression(self.tokenizer.decode(partial[2:]), False)
        allowed, done = self._walk(["[", '"', "zs", "core", '"', ",", '"', "r", '"', ",", "22]"])
        self.assertEqual(allowed(0, done), [self.tokenizer.eos_token_id])

    def test_nested_language_all_operators_and_path_depth(self):
        trees = (
            [[op, "market"] for op in ("abs", "logabs")]
            + [[op, "r", "ext"] for op in ("add", "sub", "mul", "div")]
            + [[op, "r", n] for op in ("lag", "mean", "std", "zscore") for n in (2, 5, 10, 22)]
        )
        trees.append(
            ["add", ["sub", ["abs", "r"], ["logabs", "market"]], ["mul", ["std", "ext", 22], ["mean", "r", 5]]]
        )
        for tree in trees:
            raw = json.dumps(tree, separators=(",", ":"))
            with self.subTest(raw=raw):
                allowed, final = self._walk(raw, True)
                self.assertEqual(allowed(0, final), [self.tokenizer.eos_token_id])
                self.assertTrue(parse_expression(raw, True))
        allowed, leaf = self._walk('["abs",' * 3)
        self.assertNotIn(self.tokenizer.convert_tokens_to_ids("["), allowed(0, leaf))
        self.assertIn(self.tokenizer.convert_tokens_to_ids('"'), allowed(0, leaf))

    def test_hf_logit_mask_and_source_availability(self):
        tokenizer = self.tokenizer
        prefix = torch.tensor([[tokenizer.pad_token_id, tokenizer.convert_tokens_to_ids('"')]])
        for has_external in (True, False):
            allowed = make_allowed_tokens(tokenizer, 1, has_external)
            processor = PrefixConstrainedLogitsProcessor(allowed, num_beams=1)
            logits = processor(prefix, torch.zeros(1, len(tokenizer)))[0]
            self.assertEqual(torch.isfinite(logits[tokenizer.convert_tokens_to_ids("e")]).item(), has_external)
            self.assertTrue(torch.isneginf(logits[tokenizer.eos_token_id]))
            self.assertTrue(torch.isneginf(logits[tokenizer.convert_tokens_to_ids(" ")]))
        with self.assertRaises(ValueError):
            parse_expression('"ext"', False)

    def test_free_json_and_rejections(self):
        self.assertEqual(
            parse_expression(' \n["div", "\\u0072", \t["std", "market", 22 ] ] ', False), "r/std(market,22)"
        )
        self.assertEqual(parse_expression('["sub","r","r"]', False), "r-r")
        bad = (
            "2",
            "null",
            '```json\n"r"\n```',
            '"r" "r"',
            '"r" extra',
            '["neg","r"]',
            '["min","r",5]',
            '["std","r",true]',
            '["mean","r",2.0]',
            '["lag","r",11]',
            '["add","r",2]',
            '["mul","r"]',
            '["div","r","market","ext"]',
            '["abs",["abs",["abs",["abs","r"]]]]',
            '["std","r",2',
            "{}",
        )
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_expression(raw, True)
