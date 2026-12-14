"""Task cards and pinned UCI files for seven prospective, grouped regression benchmarks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    number: int
    file: str
    sha256: str
    headers: tuple[str, ...]
    group: str
    url: str = ""

    @property
    def download(self):
        return self.url or f"https://archive.ics.uci.edu/static/public/{self.number}/data.csv"


SOURCES = {
    "auto": Source(
        9,
        "auto.csv",
        "240f4657d747fe105f3c992251daba65f926ef54c4dec3cde34e398e8cf5da9c",
        (
            "car_name",
            "cylinders",
            "displacement",
            "horsepower",
            "weight",
            "acceleration",
            "model_year",
            "origin",
            "mpg",
        ),
        "vehicle name",
    ),
    "abalone": Source(
        1,
        "abalone.csv",
        "25f3dc964447fcb3d68cf1048c04ed69d1474771c4fb34318e10778800a4342f",
        (
            "Sex",
            "Length",
            "Diameter",
            "Height",
            "Whole_weight",
            "Shucked_weight",
            "Viscera_weight",
            "Shell_weight",
            "Rings",
        ),
        "sex and measured specimen dimensions and masses",
    ),
    "wine": Source(
        186,
        "wine.csv",
        "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e",
        (
            "fixed acidity",
            "volatile acidity",
            "citric acid",
            "residual sugar",
            "chlorides",
            "free sulfur dioxide",
            "total sulfur dioxide",
            "density",
            "pH",
            "sulphates",
            "alcohol",
            "quality",
        ),
        "complete measured chemistry profile",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
    ),
    "forest": Source(
        162,
        "forest.csv",
        "0d6586a1fa52f55bef48578aef14eb97273f1e9330e1a53423df497a77065253",
        ("X", "Y", "month", "day", "FFMC", "DMC", "DC", "ISI", "temp", "RH", "wind", "rain", "area"),
        "spatial grid cell",
    ),
    "power": Source(
        294,
        "power.csv",
        "3c1fc11025f8424f8d95802d8b7086dffd3f73a552c6dcab3d973620986194b2",
        ("AT", "V", "AP", "RH", "PE"),
        "complete operating conditions",
    ),
    "yacht": Source(
        243,
        "yacht.data",
        "00dfecc0fc01ddd4c90b558a3ac11b246df8ebcfea130724223475a9a67f0ea1",
        ("buoy", "prism", "slender", "beam_draft", "length_beam", "froude", "resistance"),
        "hull geometry across all speeds",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00243/yacht_hydrodynamics.data",
    ),
    "building": Source(
        242,
        "building.csv",
        "db44dbe453acd464b5cf65be2fb01a28aa9c5b2630300e65fbe28cde35f5d96f",
        ("X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "Y1", "Y2"),
        "building geometry across orientations and glazing",
    ),
}


def _card(task, domain, title, description, inputs):
    return {
        "title": title,
        "description": description,
        "inputs": inputs,
        "domain": domain,
        "naive": [],
        "split": "60/20/20 by ranked SHA-256 of independent groups",
        "clusters": SOURCES[task].group,
        "url": f"https://archive.ics.uci.edu/dataset/{SOURCES[task].number}",
        "license": "CC BY 4.0",
    }


STATIC_CARDS = {
    "auto": _card(
        "auto",
        "Automotive efficiency",
        "Vehicle fuel economy",
        "Predict US miles per gallon from the specifications of a vehicle whose name was held out.",
        {
            "cyl": "cylinder count",
            "disp": "engine displacement, cubic inches",
            "hp": "horsepower",
            "weight": "weight in pounds",
            "accel": "acceleration time in seconds",
            "year": "model year minus 1900",
            "europe": "European origin indicator",
            "japan": "Japanese origin indicator",
        },
    ),
    "abalone": _card(
        "abalone",
        "Marine ecology",
        "Abalone ring count",
        "Predict shell ring count in an individual abalone using physical measurements. Sizes and masses are supplied on the archive's numeric scales.",
        {
            "length": "longest shell length",
            "diam": "shell diameter",
            "height": "height with meat",
            "whole": "whole weight",
            "meat": "shucked meat weight",
            "viscera": "viscera weight",
            "shell": "dried shell weight",
            "female": "adult female indicator",
            "infant": "immature specimen indicator",
        },
    ),
    "wine": _card(
        "wine",
        "Food chemistry",
        "Red wine sensory score",
        "Predict an expert sensory quality score on a 0–10 scale from red Vinho Verde chemical measurements.",
        {
            "fixed": "fixed acidity",
            "volatile": "volatile acidity",
            "citric": "citric acid",
            "sugar": "residual sugar",
            "chloride": "chlorides",
            "free_so2": "free sulfur dioxide",
            "total_so2": "total sulfur dioxide",
            "density": "density",
            "ph": "pH",
            "sulphate": "sulphates",
            "alcohol": "alcohol by volume, percent",
        },
    ),
    "forest": _card(
        "forest",
        "Wildfire ecology",
        "Burned area at an observed fire",
        "Predict log(1 + final area in hectares) for a reported fire in a held-out spatial cell in the Montesinho park. Weather and fire-danger indices describe the fire day.",
        {
            "x": "east grid index",
            "y": "north grid index",
            "month_sin": "sine of calendar month",
            "month_cos": "cosine of calendar month",
            "weekend": "weekend flag",
            "ffmc": "fine fuel moisture code",
            "dmc": "duff moisture code",
            "dc": "drought code",
            "isi": "initial spread index",
            "temp": "temperature Celsius",
            "rh": "relative humidity percent",
            "wind": "wind km/h",
            "rain": "rain mm/m2",
        },
    ),
    "power": _card(
        "power",
        "Thermal power generation",
        "Power plant output",
        "Predict hourly net electrical output in megawatts for a combined-cycle plant at full load, conditional on four measured ambient and operating conditions.",
        {
            "temp": "ambient air Celsius",
            "vacuum": "exhaust vacuum in cm Hg",
            "pressure": "ambient pressure mbar",
            "rh": "relative humidity percent",
        },
    ),
    "yacht": _card(
        "yacht",
        "Naval hydrodynamics",
        "Sailing yacht hull resistance",
        "Predict residuary resistance per unit weight of displacement for a held-out yacht hull at a specified dimensionless speed.",
        {
            "buoy": "dimensionless longitudinal centre of buoyancy",
            "prism": "prismatic coefficient",
            "slender": "length to displacement ratio",
            "beam_draft": "beam to draught ratio",
            "length_beam": "length to beam ratio",
            "froude": "Froude number, dimensionless speed",
        },
    ),
    "building": _card(
        "building",
        "Building energy design",
        "Simulated heating load",
        "Predict simulated building heating load for a held-out geometry. Cooling load is unavailable. Orientation and glazing distribution are categorical indicators.",
        {
            "compact": "relative compactness",
            "surface": "surface area",
            "wall": "wall area",
            "roof": "roof area",
            "height": "overall height",
            "glass": "glazing area proportion",
            **{f"orient{i}": f"orientation category {i} indicator" for i in (3, 4, 5)},
            **{f"dist{i}": f"glazing distribution category {i} indicator" for i in range(1, 6)},
        },
    ),
}
