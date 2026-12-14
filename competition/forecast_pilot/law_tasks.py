"""Generate synthetic physical-law tasks and the real range-split tasks that score a law-trained proposer."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from competition.forecast_pilot import kernel_generation as native
from competition.forecast_pilot import suite_generation as suite
from competition.forecast_pilot.ceiling_study import load_task
from competition.forecast_pilot.domain_data import DomainData
from competition.forecast_pilot.regime_study import RANGE_AXES, range_split
from competition.forecast_pilot.suite_data import CARDS as SUITE_CARDS

ROWS = 240
NOISE = (0.03, 0.10)
HELD_OUT_FAMILIES = ("saturation", "hinge", "root")
REAL_TASKS = ("yacht", "concrete", "airfoil", "building")
# Training and evaluation must never share a law, so these identifiers and words never enter a training card.
EVAL_IDENTIFIERS = frozenset(
    {
        "froude",
        "buoy",
        "prism",
        "slender",
        "beam_draft",
        "length_beam",
        "cement",
        "slag",
        "ash",
        "water",
        "plastic",
        "coarse",
        "fine",
        "age",
        "frequency",
        "angle",
        "chord",
        "speed",
        "thickness",
        "compact",
        "surface",
        "wall",
        "roof",
        "height",
        "glass",
    }
)
EVAL_WORDS = frozenset({"yacht", "hull", "concrete", "airfoil", "heating", "building", "resistance", "strength"})
# Concrete and airfoil came from cards in the domain study; these restate them in the suite card shape.
DOMAIN_CARDS = {
    "concrete": {
        "title": "Concrete compressive strength",
        "description": "Predict concrete compressive strength (MPa) of a mix at a given curing age.",
        "inputs": {
            "cement": "cement content (kg/m3)",
            "slag": "blast furnace slag content (kg/m3)",
            "ash": "fly ash content (kg/m3)",
            "water": "water content (kg/m3)",
            "plastic": "superplasticizer content (kg/m3)",
            "coarse": "coarse aggregate content (kg/m3)",
            "fine": "fine aggregate content (kg/m3)",
            "age": "curing age (days)",
        },
    },
    "airfoil": {
        "title": "Airfoil self-noise",
        "description": "Predict airfoil sound pressure level (dB) in a wind tunnel test.",
        "inputs": {
            "frequency": "frequency (Hz)",
            "angle": "angle of attack (degrees)",
            "chord": "chord length (m)",
            "speed": "free-stream velocity (m/s)",
            "thickness": "suction-side boundary-layer displacement thickness (m)",
        },
    },
}


@dataclass(frozen=True)
class Story:
    """One cover story: a domain, its inputs with ranges, the law and the axis to extrapolate along."""

    family: str
    title: str
    description: str
    inputs: dict  # name -> (meaning with unit, low, high, log-uniform)
    distractors: dict  # name -> (meaning with unit, low, high, log-uniform)
    axis: str
    law: object  # (frame, rng) -> (clean target, reference formula in the pilot grammar)


def _radiation(f, rng):
    e = rng.uniform(0.9, 1.1)
    y = e * 5.67e-8 * f.emissivity * f.area * (f.plate_temp**4 - f.ambient_temp**4)
    return y, "emissivity*area*(sq(sq(plate_temp))-sq(sq(ambient_temp)))"


def _jet_noise(f, rng):
    p = rng.choice([7.5, 8.0, 8.5])
    y = 1e-14 * rng.uniform(0.5, 2.0) * f.density * f.nozzle_diameter**2 * f.exit_velocity**p
    return y, "density*sq(nozzle_diameter)*sq(sq(sq(exit_velocity)))"


def _fan(f, rng):
    y = rng.uniform(0.5, 2.0) * 1e-3 * f.air_density * f.rpm_hundreds**3 * f.blade_diameter**5
    return y, "air_density*rpm_hundreds*sq(rpm_hundreds)*sq(sq(blade_diameter))*blade_diameter"


def _reaction(f, rng):
    ea = rng.uniform(4000, 9000)
    y = rng.uniform(1e4, 1e6) * f.catalyst_load * np.exp(-ea / f.reactor_temp)
    return y, "catalyst_load*exp(-6000/reactor_temp)"


def _battery_aging(f, rng):
    ea = rng.uniform(3000, 7000)
    y = rng.uniform(1e5, 1e7) * np.exp(-ea / f.storage_temp) * (0.5 + f.charge_state)
    return y, "exp(-5000/storage_temp)*(0.5+charge_state)"


def _creep(f, rng):
    y = f.stress * (rng.uniform(0.5, 2.0) + rng.uniform(0.2, 0.6) * np.log(1 + f.hours / rng.uniform(0.5, 3)))
    return y, "stress*log(1+hours)"


def _tempering(f, rng):
    c = rng.uniform(15, 22)
    y = 80 - rng.uniform(0.002, 0.004) * f.temper_temp * (c + np.log10(f.temper_hours))
    return y, "temper_temp*log(temper_hours)"


def _illuminance(f, rng):
    y = rng.uniform(0.8, 1.2) * f.intensity / f.distance**2
    return y, "intensity/sq(distance)"


def _coulomb(f, rng):
    y = 8.99 * rng.uniform(0.8, 1.2) * f.charge_a * f.charge_b / f.separation**2
    return y, "charge_a*charge_b/sq(separation)"


def _activity(f, rng):
    y = f.initial_activity * np.exp(-0.693 * f.elapsed_days / rng.uniform(8, 30))
    return y, "initial_activity*exp(-0.04*elapsed_days)"


def _plasma(f, rng):
    y = f.dose / f.body_mass * np.exp(-rng.uniform(0.1, 0.4) * f.hours_after)
    return y, "dose/body_mass*exp(-0.25*hours_after)"


def _pipe(f, rng):
    y = rng.uniform(0.5, 2.0) * f.pipe_length * f.flow_rate**2 / f.pipe_diameter**5
    return y, "pipe_length*sq(flow_rate)/(sq(sq(pipe_diameter))*pipe_diameter)"


def _beam(f, rng):
    y = rng.uniform(0.8, 1.2) * 4 * f.load * f.span**3 / (f.modulus * f.width * f.depth**3)
    return y, "load*span*sq(span)/(modulus*width*depth*sq(depth))"


def _enzyme(f, rng):
    km = rng.uniform(0.5, 5)
    y = rng.uniform(5, 20) * f.enzyme_mg * f.substrate / (km + f.substrate)
    return y, "enzyme_mg*substrate/(2+substrate)"


def _photosynthesis(f, rng):
    k = rng.uniform(100, 400)
    y = rng.uniform(10, 30) * f.leaf_area * f.light / (k + f.light)
    return y, "leaf_area*light/(250+light)"


def _cooling(f, rng):
    base = rng.uniform(16, 20)
    y = rng.uniform(0.5, 2.0) * f.floor_area * np.maximum(0, f.outdoor_temp - base) + rng.uniform(5, 20)
    return y, "floor_area*pos(outdoor_temp-18)"


def _weir(f, rng):
    y = rng.uniform(1.5, 2.0) * f.crest_width * np.maximum(0, f.water_level - f.crest_level) ** 1.5
    return y, "crest_width*pos(water_level-crest_level)*sqrt(pos(water_level-crest_level))"


def _orifice(f, rng):
    y = rng.uniform(0.55, 0.65) * f.orifice_area * np.sqrt(2 * 9.81 * f.water_head)
    return y, "orifice_area*sqrt(water_head)"


def _pendulum(f, rng):
    y = 2 * 3.14159 * np.sqrt(f.rod_length / rng.uniform(9.7, 9.9)) * (1 + f.swing_angle**2 / 16)
    return y, "sqrt(rod_length)"


def _ranges(**inputs):
    return inputs


STORIES = (
    Story(
        "power",
        "Radiant heat from a hot plate",
        "Predict net radiated power (W) from a flat metal plate to its surroundings.",
        _ranges(
            plate_temp=("plate surface temperature (K)", 320, 900, False),
            ambient_temp=("surroundings temperature (K)", 280, 310, False),
            emissivity=("surface emissivity (0 to 1)", 0.2, 0.95, False),
            area=("plate area (m2)", 0.1, 2.0, False),
        ),
        _ranges(paint_code=("paint batch code number", 1, 9, False), humidity=("room humidity (%)", 20, 80, False)),
        "plate_temp",
        _radiation,
    ),
    Story(
        "power",
        "Jet exhaust noise",
        "Predict acoustic power (W) radiated by a subsonic jet exhaust.",
        _ranges(
            exit_velocity=("jet exit velocity (m/s)", 60, 300, False),
            nozzle_diameter=("nozzle diameter (m)", 0.05, 0.5, False),
            density=("jet gas density (kg/m3)", 0.6, 1.3, False),
        ),
        _ranges(fuel_flow=("fuel flow setting (%)", 20, 100, False), microphone=("microphone index", 1, 8, False)),
        "exit_velocity",
        _jet_noise,
    ),
    Story(
        "power",
        "Centrifugal fan shaft power",
        "Predict shaft power (kW) drawn by a centrifugal fan.",
        _ranges(
            rpm_hundreds=("rotation speed (hundreds of rpm)", 5, 30, False),
            blade_diameter=("impeller diameter (m)", 0.3, 1.2, False),
            air_density=("air density (kg/m3)", 1.0, 1.3, False),
        ),
        _ranges(duct_label=("duct label number", 1, 6, False), motor_age=("motor age (years)", 0, 15, False)),
        "rpm_hundreds",
        _fan,
    ),
    Story(
        "arrhenius",
        "Catalytic reaction rate",
        "Predict the reaction rate (mol/s) in a stirred catalytic reactor.",
        _ranges(
            reactor_temp=("reactor temperature (K)", 300, 480, False),
            catalyst_load=("catalyst loading (g)", 1, 20, False),
        ),
        _ranges(stirrer=("stirrer setting", 1, 5, False), pressure=("headspace pressure (bar)", 1, 3, False)),
        "reactor_temp",
        _reaction,
    ),
    Story(
        "arrhenius",
        "Battery calendar aging",
        "Predict monthly capacity fade (%) of a lithium-ion cell in storage.",
        _ranges(
            storage_temp=("storage temperature (K)", 273, 333, False),
            charge_state=("state of charge (0 to 1)", 0.1, 1.0, False),
        ),
        _ranges(cell_lot=("cell lot number", 1, 12, False), shelf=("shelf position", 1, 4, False)),
        "storage_temp",
        _battery_aging,
    ),
    Story(
        "logtime",
        "Polymer creep strain",
        "Predict creep strain (%) of a polymer bar under constant load.",
        _ranges(
            hours=("time under load (hours)", 0.1, 5000, True),
            stress=("applied stress (MPa)", 2, 20, False),
        ),
        _ranges(color=("pigment code", 1, 6, False), rig=("test rig number", 1, 4, False)),
        "hours",
        _creep,
    ),
    Story(
        "logtime",
        "Tempered steel hardness",
        "Predict Rockwell hardness of a steel part after tempering.",
        _ranges(
            temper_temp=("tempering temperature (K)", 450, 900, False),
            temper_hours=("tempering time (hours)", 0.1, 200, True),
        ),
        _ranges(furnace=("furnace number", 1, 3, False), part_mass=("part mass (kg)", 0.5, 10, False)),
        "temper_hours",
        _tempering,
    ),
    Story(
        "inverse_square",
        "Lamp illuminance",
        "Predict illuminance (lux) on a sensor facing a small lamp.",
        _ranges(
            distance=("lamp to sensor distance (m)", 0.3, 6, False),
            intensity=("lamp luminous intensity (cd)", 50, 2000, False),
        ),
        _ranges(room_temp=("room temperature (C)", 15, 30, False), sensor_id=("sensor id", 1, 5, False)),
        "distance",
        _illuminance,
    ),
    Story(
        "inverse_square",
        "Force between charged spheres",
        "Predict electrostatic force (mN) between two small charged spheres.",
        _ranges(
            separation=("centre separation (m)", 0.05, 1.0, False),
            charge_a=("charge on sphere A (nC)", 1, 50, False),
            charge_b=("charge on sphere B (nC)", 1, 50, False),
        ),
        _ranges(humidity=("air humidity (%)", 20, 70, False), trial=("trial number", 1, 10, False)),
        "separation",
        _coulomb,
    ),
    Story(
        "decay",
        "Radioactive source activity",
        "Predict measured activity (kBq) of a radioactive calibration source.",
        _ranges(
            elapsed_days=("days since calibration", 0, 120, False),
            initial_activity=("activity at calibration (kBq)", 10, 500, False),
        ),
        _ranges(detector=("detector number", 1, 4, False), lab_temp=("lab temperature (C)", 18, 26, False)),
        "elapsed_days",
        _activity,
    ),
    Story(
        "decay",
        "Drug plasma concentration",
        "Predict drug plasma concentration (mg/L) after a single intravenous dose.",
        _ranges(
            hours_after=("hours after the dose", 0, 24, False),
            dose=("dose (mg)", 50, 500, False),
            body_mass=("patient body mass (kg)", 45, 110, False),
        ),
        _ranges(clinic=("clinic number", 1, 5, False), patient_age=("patient age (years)", 20, 80, False)),
        "hours_after",
        _plasma,
    ),
    Story(
        "product",
        "Pipe pressure drop",
        "Predict pressure drop (kPa) along a straight water pipe in turbulent flow.",
        _ranges(
            flow_rate=("volumetric flow rate (L/s)", 1, 40, False),
            pipe_diameter=("inner diameter (cm)", 2, 15, False),
            pipe_length=("pipe length (m)", 5, 200, False),
        ),
        _ranges(pipe_age=("pipe age (years)", 0, 30, False), site=("site number", 1, 6, False)),
        "flow_rate",
        _pipe,
    ),
    Story(
        "product",
        "Cantilever beam deflection",
        "Predict tip deflection (mm) of a rectangular cantilever beam under an end load.",
        _ranges(
            span=("beam span (m)", 0.5, 4, False),
            load=("end load (kN)", 0.5, 10, False),
            modulus=("elastic modulus (GPa)", 70, 210, False),
            width=("section width (cm)", 2, 10, False),
            depth=("section depth (cm)", 4, 20, False),
        ),
        _ranges(supplier=("supplier code", 1, 4, False), finish=("surface finish grade", 1, 3, False)),
        "span",
        _beam,
    ),
    Story(
        "saturation",
        "Enzyme reaction velocity",
        "Predict initial reaction velocity (umol/min) of an enzyme assay.",
        _ranges(
            substrate=("substrate concentration (mM)", 0.05, 40, True),
            enzyme_mg=("enzyme amount (mg)", 0.1, 2, False),
        ),
        _ranges(plate=("assay plate number", 1, 8, False), buffer_lot=("buffer lot", 1, 5, False)),
        "substrate",
        _enzyme,
    ),
    Story(
        "saturation",
        "Leaf photosynthesis",
        "Predict net CO2 uptake (umol/s) of a leaf in a gas-exchange chamber.",
        _ranges(
            light=("photosynthetic photon flux (umol/m2/s)", 10, 2000, True),
            leaf_area=("leaf area (cm2)", 5, 60, False),
        ),
        _ranges(plant=("plant number", 1, 12, False), chamber_temp=("chamber temperature (C)", 20, 28, False)),
        "light",
        _photosynthesis,
    ),
    Story(
        "hinge",
        "Office cooling energy",
        "Predict daily cooling electricity (kWh) of an office floor.",
        _ranges(
            outdoor_temp=("daily mean outdoor temperature (C)", 0, 38, False),
            floor_area=("conditioned floor area (100 m2)", 2, 20, False),
        ),
        _ranges(weekday=("day of week number", 1, 7, False), occupancy=("occupancy (%)", 20, 100, False)),
        "outdoor_temp",
        _cooling,
    ),
    Story(
        "hinge",
        "Weir overflow discharge",
        "Predict discharge (m3/s) over a sharp-crested weir in a channel.",
        _ranges(
            water_level=("upstream water level (m)", 0.5, 3.0, False),
            crest_level=("weir crest level (m)", 0.8, 1.2, False),
            crest_width=("crest width (m)", 1, 8, False),
        ),
        _ranges(gauge=("gauge number", 1, 3, False), water_temp=("water temperature (C)", 4, 20, False)),
        "water_level",
        _weir,
    ),
    Story(
        "root",
        "Tank orifice outflow",
        "Predict outflow (L/s) through a small orifice at the base of a tank.",
        _ranges(
            water_head=("water depth above the orifice (m)", 0.05, 10, True),
            orifice_area=("orifice area (cm2)", 1, 30, False),
        ),
        _ranges(tank=("tank number", 1, 4, False), valve_age=("valve age (years)", 0, 20, False)),
        "water_head",
        _orifice,
    ),
    Story(
        "root",
        "Pendulum period",
        "Predict the swing period (s) of a laboratory pendulum.",
        _ranges(
            rod_length=("pendulum length (m)", 0.05, 8, True),
            swing_angle=("release angle (rad)", 0.05, 0.4, False),
        ),
        _ranges(bob_mass=("bob mass (kg)", 0.1, 2, False), bench=("bench number", 1, 5, False)),
        "rod_length",
        _pendulum,
    ),
)


def _draw(spec, size, rng):
    _, low, high, log = spec
    return np.exp(rng.uniform(np.log(low), np.log(high), size)) if log else rng.uniform(low, high, size)


def build_task(story: Story, seed: int) -> dict:
    """Draw one task from a story: rows, a noisy target, the range split along the story's axis and a card.

    Each draw keeps every law input and a random subset of the distractors, so identical cards rarely repeat.
    """
    rng = np.random.default_rng(seed)
    kept = [name for name in story.distractors if rng.random() < 0.6]
    specs = {**story.inputs, **{name: story.distractors[name] for name in kept}}
    frame = pd.DataFrame({name: _draw(spec, ROWS, rng) for name, spec in specs.items()})
    clean, reference = story.law(frame, rng)
    clean = np.asarray(clean, dtype=float)
    target = clean * np.exp(rng.normal(0, rng.uniform(*NOISE), ROWS))
    data = range_split(DomainData(frame, pd.Series(target), np.full(ROWS, "train"), np.arange(ROWS)), story.axis)
    card = {
        "title": story.title,
        "description": story.description,
        "inputs": {name: specs[name][0] for name in rng.permutation(list(specs))},
    }
    return {
        "id": f"{story.family}/{story.title}/{seed}",
        "family": story.family,
        "card": card,
        "axis": story.axis,
        "reference": reference,
        "data": data,
    }


def build_tasks(families: tuple[str, ...], count: int, seed: int) -> list[dict]:
    """Draw ``count`` tasks, cycling through the stories of ``families`` with per-task seeds from ``seed``."""
    stories = [s for s in STORIES if s.family in families]
    if not stories:
        raise ValueError(f"No stories for families {families}")
    seeds = np.random.default_rng(seed).integers(0, 2**31, count)
    return [build_task(stories[i % len(stories)], int(s)) for i, s in enumerate(seeds)]


def training_families() -> tuple[str, ...]:
    """Return every story family not held out for evaluation."""
    return tuple(dict.fromkeys(s.family for s in STORIES if s.family not in HELD_OUT_FAMILIES))


def messages(card: dict) -> list[dict]:
    """Render a card in the ten-task screen's prompt shape, so training and evaluation prompts match."""
    inputs = json.dumps(card["inputs"], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    parts = [
        card["title"],
        card["description"],
        "Exact input identifiers with their meanings and units: " + inputs,
        suite.INSTRUCTION,
        suite.EXAMPLE,
    ]
    return [{"role": "system", "content": suite.SYSTEM}, {"role": "user", "content": "\n".join(parts)}]


def real_cards() -> dict[str, dict]:
    """Return the suite-shaped card of each real task."""
    public = suite.public_cards(SUITE_CARDS)
    return {name: public.get(name) or DOMAIN_CARDS[name] for name in REAL_TASKS}


def real_tasks(suite_cache: Path, domain_cache: Path) -> list[dict]:
    """Load the four real tasks on their range splits with all rows, test included."""
    tasks = []
    for name, card in real_cards().items():
        data = load_task(name, suite_cache, domain_cache, include_test=True)
        missing = set(card["inputs"]) - set(data.features.columns)
        if missing:
            raise ValueError(f"Card for {name} names inputs the data lacks: {sorted(missing)}")
        tasks.append(
            {
                "id": f"real/{name}",
                "family": "real",
                "card": card,
                "axis": RANGE_AXES[name],
                "reference": None,
                "data": range_split(data, RANGE_AXES[name]),
            }
        )
    return tasks


def card_violations(card: dict) -> list[str]:
    """List evaluation identifiers or domain words a training card contains; an empty list means clean."""
    text = " ".join([card["title"], card["description"], *card["inputs"].values()]).lower()
    words = set(text.replace("(", " ").replace(")", " ").replace(",", " ").split())
    return sorted((set(card["inputs"]) & EVAL_IDENTIFIERS) | (words & EVAL_WORDS))


def card_digest(card: dict) -> str:
    """Hash a card canonically, for freezing task lists."""
    return native._hash_object(card)
