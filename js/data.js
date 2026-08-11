/**
 * data.js — Synthetic used-car dataset generator.
 *
 * Mirrors the kind of raw CSV you'd load with pandas.read_csv().
 * Deliberately produces HIGH-CARDINALITY categoricals:
 *   ~20 makes × 4-8 models × 3-5 trims  =>  several hundred unique
 *   (make, model, trim) combinations — the core challenge of the project.
 */

/* ---------------------------------------------------------------- */
/* Seeded PRNG (mulberry32) so results are reproducible, like       */
/* setting random_state=42 in scikit-learn.                          */
/* ---------------------------------------------------------------- */
function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const CAR_CATALOG = {
  Toyota:        { base: 27000, rel: 1.00, models: { Corolla: 0.78, Camry: 1.00, RAV4: 1.12, Highlander: 1.45, Tacoma: 1.30, Prius: 0.95, '4Runner': 1.50 } },
  Honda:         { base: 26500, rel: 0.98, models: { Civic: 0.82, Accord: 1.02, 'CR-V': 1.10, Pilot: 1.42, Odyssey: 1.30, 'HR-V': 0.90 } },
  Ford:          { base: 28000, rel: 0.88, models: { Focus: 0.70, Fusion: 0.88, Escape: 1.00, Explorer: 1.30, 'F-150': 1.55, Mustang: 1.25, Edge: 1.12 } },
  Chevrolet:     { base: 27500, rel: 0.86, models: { Cruze: 0.68, Malibu: 0.85, Equinox: 0.98, Traverse: 1.28, Silverado: 1.55, Camaro: 1.22, Tahoe: 1.85 } },
  Nissan:        { base: 25500, rel: 0.88, models: { Sentra: 0.75, Altima: 0.95, Rogue: 1.05, Murano: 1.22, Pathfinder: 1.35, Frontier: 1.18 } },
  Hyundai:       { base: 24000, rel: 0.92, models: { Elantra: 0.80, Sonata: 0.98, Tucson: 1.05, 'Santa Fe': 1.25, Kona: 0.90, Palisade: 1.50 } },
  Kia:           { base: 23500, rel: 0.92, models: { Forte: 0.78, Optima: 0.95, Sportage: 1.02, Sorento: 1.25, Soul: 0.82, Telluride: 1.55 } },
  Volkswagen:    { base: 27000, rel: 0.85, models: { Jetta: 0.80, Passat: 0.95, Golf: 0.90, Tiguan: 1.08, Atlas: 1.35 } },
  Subaru:        { base: 26500, rel: 0.97, models: { Impreza: 0.80, Legacy: 0.95, Crosstrek: 1.00, Forester: 1.08, Outback: 1.15, Ascent: 1.35 } },
  Mazda:         { base: 25500, rel: 0.95, models: { Mazda3: 0.82, Mazda6: 0.98, 'CX-30': 0.95, 'CX-5': 1.08, 'CX-9': 1.32 } },
  BMW:           { base: 45000, rel: 0.82, models: { '3 Series': 1.00, '5 Series': 1.30, 'X1': 0.92, 'X3': 1.12, 'X5': 1.45, '7 Series': 1.75 } },
  'Mercedes-Benz': { base: 47000, rel: 0.80, models: { 'A-Class': 0.80, 'C-Class': 1.00, 'E-Class': 1.30, 'GLC': 1.15, 'GLE': 1.45, 'S-Class': 1.95 } },
  Audi:          { base: 44000, rel: 0.81, models: { A3: 0.82, A4: 1.00, A6: 1.28, Q3: 0.95, Q5: 1.15, Q7: 1.45 } },
  Lexus:         { base: 43000, rel: 1.02, models: { IS: 0.95, ES: 1.05, NX: 1.05, RX: 1.25, GX: 1.50 } },
  Volvo:         { base: 41000, rel: 0.88, models: { S60: 0.95, S90: 1.20, XC40: 0.95, XC60: 1.15, XC90: 1.45 } },
  Tesla:         { base: 48000, rel: 0.90, models: { 'Model 3': 0.90, 'Model Y': 1.05, 'Model S': 1.60, 'Model X': 1.75 } },
  Jeep:          { base: 30000, rel: 0.80, models: { Compass: 0.85, Cherokee: 1.00, 'Grand Cherokee': 1.30, Wrangler: 1.25, Gladiator: 1.35 } },
  Dodge:         { base: 29000, rel: 0.78, models: { Charger: 1.05, Challenger: 1.10, Durango: 1.25, Journey: 0.80 } },
  GMC:           { base: 32000, rel: 0.85, models: { Terrain: 0.95, Acadia: 1.15, Sierra: 1.50, Yukon: 1.80 } },
  Ram:           { base: 33000, rel: 0.84, models: { '1500': 1.35, '2500': 1.60, ProMaster: 1.10 } },
};

const TRIMS = {
  economy: ['Base', 'S', 'SE', 'SEL', 'Limited'],
  luxury:  ['Standard', 'Premium', 'Premium Plus', 'Sport', 'Prestige'],
};
const TRIM_MULT = { Base: 0.92, S: 0.96, SE: 1.00, SEL: 1.06, Limited: 1.14, Standard: 0.94, Premium: 1.02, 'Premium Plus': 1.10, Sport: 1.08, Prestige: 1.18 };

const CONDITIONS = ['Salvage', 'Fair', 'Good', 'Very Good', 'Excellent'];
const COND_MULT  = { Salvage: 0.45, Fair: 0.75, Good: 0.90, 'Very Good': 1.00, Excellent: 1.08 };

const FUELS = ['Gasoline', 'Diesel', 'Hybrid', 'Electric'];
const TRANSMISSIONS = ['Automatic', 'Manual'];

const CURRENT_YEAR = 2026;
const LUXURY_MAKES = new Set(['BMW', 'Mercedes-Benz', 'Audi', 'Lexus', 'Volvo', 'Tesla']);

function pick(rand, arr) { return arr[Math.floor(rand() * arr.length)]; }

/** Gaussian noise via Box–Muller. */
function gauss(rand) {
  let u = 0, v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/**
 * Ground-truth pricing function (unknown to the model — the model
 * must LEARN it from the data).
 */
function truePrice(row, rand) {
  const makeInfo = CAR_CATALOG[row.make];
  const msrp = makeInfo.base * makeInfo.models[row.model] * TRIM_MULT[row.trim];
  const age = CURRENT_YEAR - row.year;

  // Depreciation: steep early, then flattening. Luxury drops faster (rel).
  const dep = Math.pow(0.85 + 0.10 * (makeInfo.rel - 0.85), age);
  let price = msrp * dep;

  price *= COND_MULT[row.condition];
  price *= Math.exp(-row.mileage / 320000);          // mileage decay
  if (row.fuel === 'Electric') price *= 1.05;
  if (row.fuel === 'Hybrid')  price *= 1.04;
  if (row.fuel === 'Diesel')  price *= 1.02;
  if (row.transmission === 'Manual') price *= 0.96;
  if (row.accident) price *= 0.85;
  price *= 1 - 0.02 * Math.max(0, row.owners - 1);

  // Multiplicative noise ~ ±8%
  price *= Math.exp(gauss(rand) * 0.08);
  return Math.max(1200, Math.round(price / 50) * 50);
}

/**
 * Generate the dataset. Returns array of row objects — the JS
 * equivalent of a pandas DataFrame.
 */
function generateDataset(n = 4000, seed = 42) {
  const rand = mulberry32(seed);
  const makes = Object.keys(CAR_CATALOG);
  const rows = [];

  for (let i = 0; i < n; i++) {
    const make = pick(rand, makes);
    const models = Object.keys(CAR_CATALOG[make].models);
    const model = pick(rand, models);
    const trimPool = LUXURY_MAKES.has(make) ? TRIMS.luxury : TRIMS.economy;
    const trim = pick(rand, trimPool);

    const year = CURRENT_YEAR - Math.floor(Math.pow(rand(), 1.2) * 15) - 1; // 1..15 yrs old
    const age = CURRENT_YEAR - year;
    const mileage = Math.max(500, Math.round((age * 12000 + gauss(rand) * 9000) / 100) * 100);

    const condRoll = rand();
    let condition;
    if (condRoll < 0.03) condition = 'Salvage';
    else if (condRoll < 0.15) condition = 'Fair';
    else if (condRoll < 0.50) condition = 'Good';
    else if (condRoll < 0.85) condition = 'Very Good';
    else condition = 'Excellent';

    let fuel;
    if (make === 'Tesla') fuel = 'Electric';
    else {
      const f = rand();
      fuel = f < 0.80 ? 'Gasoline' : f < 0.90 ? 'Hybrid' : f < 0.96 ? 'Diesel' : 'Electric';
    }

    const transmission = rand() < 0.92 ? 'Automatic' : 'Manual';
    const accident = rand() < 0.18;
    const owners = 1 + Math.floor(rand() * Math.min(4, Math.ceil(age / 3)));

    const row = { id: i, make, model, trim, year, mileage, condition, fuel, transmission, accident, owners };
    row.price = truePrice(row, rand);
    rows.push(row);
  }
  return rows;
}

// Expose globally
window.CarData = { generateDataset, CAR_CATALOG, TRIMS, TRIM_MULT, CONDITIONS, FUELS, TRANSMISSIONS, LUXURY_MAKES, CURRENT_YEAR };
