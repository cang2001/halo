"""Extra training stories for the second law-training pilot, kept apart so the first pilot's tasks rebuild unchanged.

None uses a held-out family's shape (saturation, hinge, root) or an evaluation identifier or word.
"""

import numpy as np

from competition.forecast_pilot.law_tasks import Story


def _wind_turbine(f, rng):
    y = rng.uniform(0.3, 0.5) * 0.5 * f.air_density * f.rotor_area * f.wind_velocity**3 / 1000
    return y, "air_density*rotor_area*wind_velocity*sq(wind_velocity)"


def _drag(f, rng):
    y = 0.5 * rng.uniform(0.9, 1.1) * 1.2 * f.drag_coeff * f.frontal_area * f.vehicle_velocity**2
    return y, "drag_coeff*frontal_area*sq(vehicle_velocity)"


def _kinetic(f, rng):
    y = 0.5 * rng.uniform(0.95, 1.05) * f.projectile_mass * f.launch_velocity**2 / 1000
    return y, "projectile_mass*sq(launch_velocity)"


def _luminosity(f, rng):
    y = rng.uniform(0.8, 1.2) * f.star_radius**2 * (f.star_temp / 5800) ** 4
    return y, "sq(star_radius)*sq(sq(star_temp/5800))"


def _spring(f, rng):
    y = 0.5 * rng.uniform(0.9, 1.1) * f.stiffness * f.compression**2
    return y, "stiffness*sq(compression)"


def _centripetal(f, rng):
    y = rng.uniform(0.9, 1.1) * f.car_mass * f.tangential_velocity**2 / f.turn_radius / 1000
    return y, "car_mass*sq(tangential_velocity)/turn_radius"


def _leakage(f, rng):
    ea = rng.uniform(5000, 8000)
    y = rng.uniform(1e6, 1e8) * f.junction_area * np.exp(-ea / f.junction_temp)
    return y, "junction_area*exp(-6500/junction_temp)"


def _spoilage(f, rng):
    ea = rng.uniform(6000, 10000)
    y = rng.uniform(1e8, 1e11) * f.initial_count * np.exp(-ea / f.storage_kelvin) / 1e6
    return y, "initial_count*exp(-8000/storage_kelvin)"


def _vapor(f, rng):
    latent = rng.uniform(4000, 5000)
    y = rng.uniform(5e7, 2e8) * np.exp(-latent / f.liquid_temp)
    return y, "exp(-4500/liquid_temp)"


def _sound_level(f, rng):
    y = 10 * np.log10(f.source_watts / 1e-12) - 20 * np.log10(f.listener_distance) - rng.uniform(10, 12)
    return y, "log(source_watts)-2*log(listener_distance)"


def _settlement(f, rng):
    y = f.layer_depth * rng.uniform(0.01, 0.03) * np.log10(1 + f.days_loaded / rng.uniform(1, 5)) * f.applied_load
    return y, "layer_depth*applied_load*log(1+days_loaded)"


def _learning(f, rng):
    y = f.first_time * (1 - rng.uniform(0.12, 0.2) * np.log2(f.repetitions))
    return y, "first_time*log(repetitions)"


def _rocket(f, rng):
    y = rng.uniform(0.95, 1.05) * f.exhaust_velocity * np.log(f.launch_mass / f.dry_mass)
    return y, "exhaust_velocity*log(launch_mass/dry_mass)"


def _gravity(f, rng):
    y = rng.uniform(0.9, 1.1) * 6.67 * f.mass_one * f.mass_two / f.centre_gap**2
    return y, "mass_one*mass_two/sq(centre_gap)"


def _dose_rate(f, rng):
    y = rng.uniform(0.3, 0.4) * f.source_activity / f.source_distance**2
    return y, "source_activity/sq(source_distance)"


def _intensity(f, rng):
    y = rng.uniform(0.9, 1.1) * f.speaker_watts / (4 * 3.14159 * f.listener_range**2)
    return y, "speaker_watts/sq(listener_range)"


def _capacitor(f, rng):
    y = f.start_volts * np.exp(-f.elapsed_ms / (rng.uniform(0.8, 1.2) * f.time_constant))
    return y, "start_volts*exp(-elapsed_ms/time_constant)"


def _beer_lambert(f, rng):
    y = f.lamp_power * np.exp(-rng.uniform(0.4, 0.8) * f.dye_conc * f.path_length)
    return y, "lamp_power*exp(-0.6*dye_conc*path_length)"


def _barometric(f, rng):
    y = rng.uniform(98, 104) * np.exp(-f.altitude_m / rng.uniform(7800, 8600))
    return y, "exp(-altitude_m/8000)"


def _newton_cooling(f, rng):
    y = f.start_excess * np.exp(-f.minutes_cooling / rng.uniform(15, 40))
    return y, "start_excess*exp(-0.04*minutes_cooling)"


def _gas(f, rng):
    y = rng.uniform(0.95, 1.05) * 8.314 * f.moles * f.gas_temp / f.vessel_volume
    return y, "moles*gas_temp/vessel_volume"


def _conduction(f, rng):
    y = rng.uniform(0.9, 1.1) * f.conductivity * f.slab_area * f.temp_drop / f.slab_depth
    return y, "conductivity*slab_area*temp_drop/slab_depth"


def _joule(f, rng):
    y = rng.uniform(0.95, 1.05) * f.current_amps**2 * f.coil_ohms
    return y, "sq(current_amps)*coil_ohms"


def _motor(f, rng):
    y = rng.uniform(0.9, 1.0) * 2 * 3.14159 * f.shaft_torque * f.shaft_rpm / 60 / 1000
    return y, "shaft_torque*shaft_rpm"


def _darcy(f, rng):
    y = rng.uniform(0.8, 1.2) * f.permeability * f.core_area * f.pressure_drop / (f.fluid_viscosity * f.core_length)
    return y, "permeability*core_area*pressure_drop/(fluid_viscosity*core_length)"


def _colony(f, rng):
    y = f.starting_cells * np.exp(rng.uniform(0.15, 0.35) * f.incubation_hours)
    return y, "starting_cells*exp(0.25*incubation_hours)"


def _balance(f, rng):
    y = f.deposit * np.exp(rng.uniform(0.03, 0.08) * f.years_held)
    return y, "deposit*exp(0.05*years_held)"


def _infection(f, rng):
    y = f.index_cases * np.exp(rng.uniform(0.1, 0.25) * f.days_elapsed)
    return y, "index_cases*exp(0.18*days_elapsed)"


def _solar(f, rng):
    y = rng.uniform(0.15, 0.22) * f.irradiance * f.panel_area * np.cos(f.incidence_deg * 3.14159 / 180)
    return y, "irradiance*panel_area*cos(incidence_deg*3.14159/180)"


def _projectile_range(f, rng):
    y = f.launch_velocity**2 * np.sin(2 * f.launch_deg * 3.14159 / 180) / rng.uniform(9.7, 9.9)
    return y, "sq(launch_velocity)*sin(2*launch_deg*3.14159/180)"


def _r(**inputs):
    return inputs


EXTRA_STORIES = (
    Story(
        "power",
        "Wind turbine output",
        "Predict electrical output (kW) of a small wind turbine.",
        _r(
            wind_velocity=("hub wind velocity (m/s)", 3, 14, False),
            rotor_area=("swept rotor area (m2)", 10, 120, False),
            air_density=("air density (kg/m3)", 1.1, 1.3, False),
        ),
        _r(tower_id=("tower id", 1, 9, False), blade_color=("blade paint code", 1, 5, False)),
        "wind_velocity",
        _wind_turbine,
    ),
    Story(
        "power",
        "Vehicle drag force",
        "Predict aerodynamic drag force (N) on a test vehicle in a wind tunnel.",
        _r(
            vehicle_velocity=("vehicle velocity (m/s)", 5, 40, False),
            frontal_area=("frontal area (m2)", 1.5, 3.5, False),
            drag_coeff=("drag coefficient", 0.25, 0.45, False),
        ),
        _r(driver=("driver number", 1, 6, False), tyre_brand=("tyre brand code", 1, 4, False)),
        "vehicle_velocity",
        _drag,
    ),
    Story(
        "power",
        "Projectile kinetic energy",
        "Predict kinetic energy (kJ) of a projectile leaving a launcher.",
        _r(
            launch_velocity=("launch velocity (m/s)", 20, 300, False),
            projectile_mass=("projectile mass (kg)", 0.1, 5, False),
        ),
        _r(range_lane=("range lane number", 1, 6, False), batch=("batch number", 1, 10, False)),
        "launch_velocity",
        _kinetic,
    ),
    Story(
        "power",
        "Star luminosity",
        "Predict luminosity (solar units) of a main-sequence star.",
        _r(
            star_temp=("effective temperature (K)", 3500, 9000, False),
            star_radius=("radius (solar radii)", 0.5, 3, False),
        ),
        _r(catalog_index=("catalog index", 1, 500, False), observer=("observatory code", 1, 7, False)),
        "star_temp",
        _luminosity,
    ),
    Story(
        "power",
        "Spring stored energy",
        "Predict elastic energy (J) stored in a compressed coil spring.",
        _r(
            compression=("compression (m)", 0.005, 0.15, False),
            stiffness=("spring constant (N/m)", 200, 5000, False),
        ),
        _r(coil_colour=("coil colour code", 1, 5, False), bench_temp=("bench temperature (C)", 15, 28, False)),
        "compression",
        _spring,
    ),
    Story(
        "power",
        "Cornering grip demand",
        "Predict the lateral force (kN) a car needs to hold a turn.",
        _r(
            tangential_velocity=("cornering velocity (m/s)", 5, 40, False),
            turn_radius=("turn radius (m)", 20, 300, False),
            car_mass=("car mass (kg)", 900, 2200, False),
        ),
        _r(track_id=("track number", 1, 8, False), lap=("lap number", 1, 20, False)),
        "tangential_velocity",
        _centripetal,
    ),
    Story(
        "arrhenius",
        "Diode leakage current",
        "Predict reverse leakage current (nA) of a silicon diode.",
        _r(
            junction_temp=("junction temperature (K)", 290, 420, False),
            junction_area=("junction area (mm2)", 0.1, 5, False),
        ),
        _r(wafer=("wafer number", 1, 25, False), tester=("tester id", 1, 4, False)),
        "junction_temp",
        _leakage,
    ),
    Story(
        "arrhenius",
        "Food spoilage rate",
        "Predict microbial growth rate (cfu per day, millions) in a chilled product.",
        _r(
            storage_kelvin=("storage temperature (K)", 272, 300, False),
            initial_count=("initial microbial count (cfu/g)", 10, 1000, True),
        ),
        _r(pack_size=("pack size (g)", 100, 1000, False), line=("production line", 1, 5, False)),
        "storage_kelvin",
        _spoilage,
    ),
    Story(
        "arrhenius",
        "Solvent vapour pressure",
        "Predict vapour pressure (Pa) above a liquid solvent.",
        _r(liquid_temp=("liquid temperature (K)", 270, 360, False)),
        _r(vessel_litres=("vessel volume (L)", 1, 20, False), flask=("flask number", 1, 6, False)),
        "liquid_temp",
        _vapor,
    ),
    Story(
        "logtime",
        "Sound level from a machine",
        "Predict sound pressure level (dB) heard near an industrial machine.",
        _r(
            source_watts=("acoustic power of the machine (W)", 0.001, 10, True),
            listener_distance=("distance from the machine (m)", 1, 100, True),
        ),
        _r(shift=("work shift number", 1, 3, False), meter=("sound meter id", 1, 5, False)),
        "listener_distance",
        _sound_level,
    ),
    Story(
        "logtime",
        "Clay layer settlement",
        "Predict settlement (cm) of a clay layer under a new embankment.",
        _r(
            days_loaded=("days since loading", 1, 2000, True),
            layer_depth=("clay layer depth (m)", 2, 15, False),
            applied_load=("applied load (kPa)", 20, 150, False),
        ),
        _r(borehole=("borehole number", 1, 9, False), survey_team=("survey team code", 1, 4, False)),
        "days_loaded",
        _settlement,
    ),
    Story(
        "logtime",
        "Assembly learning curve",
        "Predict minutes taken per unit as workers repeat an assembly task.",
        _r(
            repetitions=("units completed so far", 1, 500, True),
            first_time=("minutes for the first unit", 20, 90, False),
        ),
        _r(station=("station number", 1, 8, False), team_size=("team size", 2, 6, False)),
        "repetitions",
        _learning,
    ),
    Story(
        "logtime",
        "Rocket stage velocity gain",
        "Predict ideal velocity gain (m/s) of a rocket stage after its burn.",
        _r(
            launch_mass=("mass at ignition (t)", 20, 200, False),
            dry_mass=("mass at burnout (t)", 5, 18, False),
            exhaust_velocity=("effective exhaust velocity (m/s)", 2500, 4500, False),
        ),
        _r(pad=("launch pad number", 1, 3, False), crew=("crew roster number", 1, 9, False)),
        "launch_mass",
        _rocket,
    ),
    Story(
        "inverse_square",
        "Gravitational pull between masses",
        "Predict the gravitational force (nN) between two lab masses.",
        _r(
            centre_gap=("distance between centres (m)", 0.05, 1.5, False),
            mass_one=("first mass (kg)", 1, 50, False),
            mass_two=("second mass (kg)", 1, 50, False),
        ),
        _r(lab_pressure=("lab air pressure (kPa)", 95, 105, False), run=("run number", 1, 12, False)),
        "centre_gap",
        _gravity,
    ),
    Story(
        "inverse_square",
        "Dose rate near a source",
        "Predict gamma dose rate (uSv/h) near a sealed radioactive source.",
        _r(
            source_distance=("distance to the source (m)", 0.2, 5, False),
            source_activity=("source activity (MBq)", 10, 1000, False),
        ),
        _r(badge=("dosimeter badge id", 1, 20, False), room_temp=("room temperature (C)", 16, 26, False)),
        "source_distance",
        _dose_rate,
    ),
    Story(
        "inverse_square",
        "Loudspeaker sound intensity",
        "Predict sound intensity (W/m2) in an open field near a loudspeaker.",
        _r(
            listener_range=("distance from the loudspeaker (m)", 1, 30, False),
            speaker_watts=("acoustic output (W)", 0.5, 20, False),
        ),
        _r(wind_gust=("wind gust level", 0, 5, False), mic=("microphone id", 1, 6, False)),
        "listener_range",
        _intensity,
    ),
    Story(
        "decay",
        "Capacitor discharge voltage",
        "Predict capacitor voltage (V) while it discharges through a fixed load.",
        _r(
            elapsed_ms=("time since discharge began (ms)", 0, 50, False),
            start_volts=("initial voltage (V)", 5, 50, False),
            time_constant=("circuit time constant (ms)", 5, 20, False),
        ),
        _r(board=("circuit board number", 1, 10, False), probe=("probe id", 1, 3, False)),
        "elapsed_ms",
        _capacitor,
    ),
    Story(
        "decay",
        "Light through a dye solution",
        "Predict transmitted light power (mW) through a dyed liquid sample.",
        _r(
            path_length=("optical path length (cm)", 0.1, 5, False),
            dye_conc=("dye concentration (mM)", 0.1, 2, False),
            lamp_power=("incident lamp power (mW)", 1, 20, False),
        ),
        _r(cuvette=("cuvette number", 1, 8, False), operator=("operator code", 1, 4, False)),
        "path_length",
        _beer_lambert,
    ),
    Story(
        "decay",
        "Air pressure at altitude",
        "Predict atmospheric pressure (kPa) measured by a weather balloon.",
        _r(altitude_m=("altitude above sea level (m)", 0, 12000, False)),
        _r(sensor_batch=("sensor batch", 1, 6, False), launch_site=("launch site", 1, 4, False)),
        "altitude_m",
        _barometric,
    ),
    Story(
        "decay",
        "Cooling of a hot casting",
        "Predict how far (K) a metal casting stays above room temperature as it cools.",
        _r(
            minutes_cooling=("minutes since removal from the mould", 0, 120, False),
            start_excess=("initial excess temperature (K)", 100, 600, False),
        ),
        _r(mould=("mould number", 1, 8, False), shift=("shift number", 1, 3, False)),
        "minutes_cooling",
        _newton_cooling,
    ),
    Story(
        "product",
        "Gas pressure in a vessel",
        "Predict gas pressure (kPa) inside a sealed steel vessel.",
        _r(
            gas_temp=("gas temperature (K)", 250, 600, False),
            moles=("amount of gas (mol)", 0.5, 10, False),
            vessel_volume=("vessel volume (L)", 5, 50, False),
        ),
        _r(valve=("valve model code", 1, 5, False), inspector=("inspector id", 1, 6, False)),
        "gas_temp",
        _gas,
    ),
    Story(
        "product",
        "Heat flow through a slab",
        "Predict steady heat flow (W) through an insulating slab.",
        _r(
            temp_drop=("temperature difference across the slab (K)", 2, 60, False),
            slab_area=("slab area (m2)", 0.5, 10, False),
            slab_depth=("slab depth (m)", 0.02, 0.3, False),
            conductivity=("thermal conductivity (W/m/K)", 0.02, 1.5, False),
        ),
        _r(supplier=("supplier code", 1, 5, False), colour=("colour code", 1, 6, False)),
        "temp_drop",
        _conduction,
    ),
    Story(
        "product",
        "Heater coil dissipation",
        "Predict electrical power (W) dissipated in a heater coil.",
        _r(
            current_amps=("current through the coil (A)", 0.5, 15, False),
            coil_ohms=("coil rating (ohms)", 2, 50, False),
        ),
        _r(socket=("socket number", 1, 6, False), ambient=("ambient temperature (C)", 10, 35, False)),
        "current_amps",
        _joule,
    ),
    Story(
        "product",
        "Motor shaft output",
        "Predict mechanical output (kW) delivered by an electric motor shaft.",
        _r(
            shaft_rpm=("shaft rotation (rpm)", 300, 3600, False),
            shaft_torque=("shaft torque (N m)", 5, 200, False),
        ),
        _r(motor_id=("motor id", 1, 12, False), cable_metres=("supply cable length (m)", 2, 30, False)),
        "shaft_rpm",
        _motor,
    ),
    Story(
        "product",
        "Flow through a rock core",
        "Predict fluid flow rate (mL/min) through a rock core in a permeameter.",
        _r(
            pressure_drop=("pressure drop across the core (kPa)", 10, 500, False),
            permeability=("core permeability (mD)", 1, 500, True),
            core_area=("core cross-section (cm2)", 5, 20, False),
            core_length=("core length (cm)", 3, 15, False),
            fluid_viscosity=("fluid viscosity (cP)", 0.5, 5, False),
        ),
        _r(rig=("permeameter rig", 1, 3, False), sample_tag=("sample tag", 1, 40, False)),
        "pressure_drop",
        _darcy,
    ),
    Story(
        "growth",
        "Bacterial colony count",
        "Predict the number of cells in a culture during early growth.",
        _r(
            incubation_hours=("hours of incubation", 0, 24, False),
            starting_cells=("cells at inoculation", 100, 5000, True),
        ),
        _r(incubator=("incubator number", 1, 4, False), medium_lot=("medium lot", 1, 9, False)),
        "incubation_hours",
        _colony,
    ),
    Story(
        "growth",
        "Savings account balance",
        "Predict the balance (currency units) of a savings account with interest compounding.",
        _r(
            years_held=("years since the deposit", 0, 40, False),
            deposit=("initial deposit", 500, 50000, True),
        ),
        _r(branch=("branch number", 1, 20, False), account_type=("account type code", 1, 3, False)),
        "years_held",
        _balance,
    ),
    Story(
        "growth",
        "Early outbreak case count",
        "Predict cumulative cases in the first weeks of an outbreak.",
        _r(
            days_elapsed=("days since the first case", 0, 40, False),
            index_cases=("initial cases", 1, 30, False),
        ),
        _r(region_code=("region code", 1, 15, False), reporting_lag=("reporting lag (days)", 0, 4, False)),
        "days_elapsed",
        _infection,
    ),
    Story(
        "cosine",
        "Solar panel output",
        "Predict electrical output (W) of a fixed solar panel at a given sun position.",
        _r(
            incidence_deg=("incidence of sunlight from the panel normal (degrees)", 0, 80, False),
            irradiance=("direct irradiance (W/m2)", 300, 1000, False),
            panel_area=("panel area (m2)", 0.5, 3, False),
        ),
        _r(inverter=("inverter id", 1, 6, False), dust_index=("dust index", 0, 5, False)),
        "incidence_deg",
        _solar,
    ),
    Story(
        "cosine",
        "Projectile range on flat ground",
        "Predict the horizontal range (m) of a projectile launched over flat ground.",
        _r(
            launch_deg=("launch elevation (degrees)", 5, 85, False),
            launch_velocity=("launch velocity (m/s)", 5, 40, False),
        ),
        _r(wind_flag=("wind flag reading", 0, 3, False), thrower=("thrower id", 1, 8, False)),
        "launch_deg",
        _projectile_range,
    ),
)
