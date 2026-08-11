/**
 * model.js — In-browser re-implementation of the Python pipeline:
 *
 *   category_encoders.TargetEncoder  ->  TargetEncoder (with smoothing)
 *   sklearn.linear_model.Ridge       ->  RidgeRegression (normal equations)
 *   sklearn.model_selection.train_test_split -> trainTestSplit
 *   sklearn.metrics.mean_absolute_error / r2_score -> mae / r2
 *
 * The point: identical concepts to the Python stack, so the live demo
 * genuinely demonstrates target encoding of high-cardinality features.
 */

/* ------------------------- utils ------------------------- */

function trainTestSplit(rows, testSize = 0.2, seed = 42) {
  // Fisher–Yates shuffle with seeded PRNG (same idea as random_state)
  const rand = (function (s) {
    return function () {
      s |= 0; s = (s + 0x6D2B79F5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  })(seed);

  const idx = rows.map((_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  const nTest = Math.round(rows.length * testSize);
  const testIdx = new Set(idx.slice(0, nTest));
  const train = [], test = [];
  rows.forEach((r, i) => (testIdx.has(i) ? test : train).push(r));
  return { train, test };
}

function mean(arr) { return arr.reduce((a, b) => a + b, 0) / arr.length; }

function mae(yTrue, yPred) {
  let s = 0;
  for (let i = 0; i < yTrue.length; i++) s += Math.abs(yTrue[i] - yPred[i]);
  return s / yTrue.length;
}

function r2(yTrue, yPred) {
  const m = mean(yTrue);
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < yTrue.length; i++) {
    ssRes += (yTrue[i] - yPred[i]) ** 2;
    ssTot += (yTrue[i] - m) ** 2;
  }
  return 1 - ssRes / ssTot;
}

function rmse(yTrue, yPred) {
  let s = 0;
  for (let i = 0; i < yTrue.length; i++) s += (yTrue[i] - yPred[i]) ** 2;
  return Math.sqrt(s / yTrue.length);
}

/* -------------------- Target Encoder -------------------- */
/**
 * Smoothed target (mean) encoding — same formula family as
 * category_encoders.TargetEncoder:
 *
 *   enc(cat) = (count * mean_cat + smoothing * global_mean)
 *              / (count + smoothing)
 *
 * Rare categories shrink toward the global mean; unseen categories
 * at predict-time get the global mean. This is exactly why target
 * encoding tames hundreds of Make/Model/Trim levels where one-hot
 * would explode into 500+ sparse columns.
 */
class TargetEncoder {
  constructor(cols, smoothing = 10) {
    this.cols = cols;
    this.smoothing = smoothing;
    this.maps = {};       // col -> Map(category -> encoded value)
    this.globalMean = 0;
  }

  fit(rows, target) {
    const y = rows.map(r => r[target]);
    this.globalMean = mean(y);

    for (const col of this.cols) {
      const stats = new Map(); // cat -> {sum, n}
      rows.forEach(r => {
        const key = this._key(r, col);
        const s = stats.get(key) || { sum: 0, n: 0 };
        s.sum += r[target]; s.n += 1;
        stats.set(key, s);
      });
      const encMap = new Map();
      stats.forEach((s, key) => {
        const catMean = s.sum / s.n;
        encMap.set(key, (s.n * catMean + this.smoothing * this.globalMean) / (s.n + this.smoothing));
      });
      this.maps[col] = encMap;
    }
    return this;
  }

  /** Composite keys let us encode interactions like make_model. */
  _key(row, col) {
    if (col.includes('+')) return col.split('+').map(c => row[c]).join('||');
    return String(row[col]);
  }

  transform(rows) {
    return rows.map(r => {
      const out = {};
      for (const col of this.cols) {
        const v = this.maps[col].get(this._key(r, col));
        out[col] = v === undefined ? this.globalMean : v; // unseen -> global mean
      }
      return out;
    });
  }

  encodeValue(row, col) {
    const v = this.maps[col].get(this._key(row, col));
    return v === undefined ? this.globalMean : v;
  }
}

/* -------------------- Ridge Regression -------------------- */
/**
 * Ridge via normal equations:  w = (XᵀX + αI)⁻¹ Xᵀy
 * Features are standardized first (like a StandardScaler in a Pipeline).
 * With ~10 dense features this closed-form solve is instant.
 */
class RidgeRegression {
  constructor(alpha = 1.0) {
    this.alpha = alpha;
    this.weights = null; this.intercept = 0;
    this.mu = null; this.sigma = null;
  }

  fit(X, y) {
    const n = X.length, d = X[0].length;

    // standardize
    this.mu = new Array(d).fill(0);
    this.sigma = new Array(d).fill(0);
    for (let j = 0; j < d; j++) {
      let s = 0; for (let i = 0; i < n; i++) s += X[i][j];
      this.mu[j] = s / n;
      let v = 0; for (let i = 0; i < n; i++) v += (X[i][j] - this.mu[j]) ** 2;
      this.sigma[j] = Math.sqrt(v / n) || 1;
    }
    const Xs = X.map(row => row.map((v, j) => (v - this.mu[j]) / this.sigma[j]));

    const yMean = mean(y);
    const yc = y.map(v => v - yMean);

    // A = XᵀX + αI  (d×d),  b = Xᵀy
    const A = Array.from({ length: d }, () => new Array(d).fill(0));
    const b = new Array(d).fill(0);
    for (let i = 0; i < n; i++) {
      const xi = Xs[i];
      for (let j = 0; j < d; j++) {
        b[j] += xi[j] * yc[i];
        for (let k = j; k < d; k++) A[j][k] += xi[j] * xi[k];
      }
    }
    for (let j = 0; j < d; j++) {
      for (let k = 0; k < j; k++) A[j][k] = A[k][j];
      A[j][j] += this.alpha;
    }

    this.weights = solveLinearSystem(A, b);
    this.intercept = yMean;
    return this;
  }

  predictOne(x) {
    let p = this.intercept;
    for (let j = 0; j < x.length; j++) {
      p += this.weights[j] * ((x[j] - this.mu[j]) / this.sigma[j]);
    }
    return p;
  }

  predict(X) { return X.map(x => this.predictOne(x)); }
}

/** Gaussian elimination with partial pivoting. */
function solveLinearSystem(A, b) {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    [M[col], M[piv]] = [M[piv], M[col]];
    const div = M[col][col] || 1e-12;
    for (let c = col; c <= n; c++) M[col][c] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  return M.map(row => row[n]);
}

/* -------------------- Full pipeline -------------------- */

const ENCODED_COLS = ['make', 'model+trim', 'make+model', 'condition', 'fuel', 'transmission'];
const FEATURE_NAMES = [
  'te_make', 'te_model_trim', 'te_make_model', 'te_condition', 'te_fuel', 'te_transmission',
  'age', 'mileage', 'log_mileage', 'accident', 'owners',
];

/**
 * Build the numeric design matrix from raw rows + fitted encoder.
 * Numeric features are used directly; categoricals go through the
 * target encoder — no one-hot explosion despite 100s of categories.
 */
function buildFeatures(rows, encoder) {
  return rows.map(r => [
    encoder.encodeValue(r, 'make'),
    encoder.encodeValue(r, 'model+trim'),
    encoder.encodeValue(r, 'make+model'),
    encoder.encodeValue(r, 'condition'),
    encoder.encodeValue(r, 'fuel'),
    encoder.encodeValue(r, 'transmission'),
    window.CarData.CURRENT_YEAR - r.year,
    r.mileage,
    Math.log1p(r.mileage),
    r.accident ? 1 : 0,
    r.owners,
  ]);
}

/**
 * Train the full pipeline. Model target = log(price) — predicting in
 * log space handles the multiplicative structure of car pricing and
 * dramatically improves MAE/R² (a standard trick in price models).
 */
function trainPipeline(rows, { testSize = 0.2, seed = 42, smoothing = 10, alpha = 2.0 } = {}) {
  const { train, test } = trainTestSplit(rows, testSize, seed);

  // Encode on log-price so encodings live in the same space as the target
  const trainLog = train.map(r => ({ ...r, log_price: Math.log(r.price) }));
  const encoder = new TargetEncoder(ENCODED_COLS, smoothing).fit(trainLog, 'log_price');

  const XTrain = buildFeatures(train, encoder);
  const yTrain = train.map(r => Math.log(r.price));
  const model = new RidgeRegression(alpha).fit(XTrain, yTrain);

  const XTest = buildFeatures(test, encoder);
  const yTestTrue = test.map(r => r.price);
  const yTestPred = model.predict(XTest).map(p => Math.exp(p));

  const yTrainTrue = train.map(r => r.price);
  const yTrainPred = model.predict(XTrain).map(p => Math.exp(p));

  // Baseline for comparison: predict the training mean price
  const baselinePred = yTestTrue.map(() => mean(yTrainTrue));

  return {
    encoder, model, train, test,
    metrics: {
      test:  { mae: mae(yTestTrue, yTestPred),  r2: r2(yTestTrue, yTestPred),  rmse: rmse(yTestTrue, yTestPred) },
      train: { mae: mae(yTrainTrue, yTrainPred), r2: r2(yTrainTrue, yTrainPred), rmse: rmse(yTrainTrue, yTrainPred) },
      baseline: { mae: mae(yTestTrue, baselinePred), r2: r2(yTestTrue, baselinePred) },
    },
    yTestTrue, yTestPred,
    featureNames: FEATURE_NAMES,
    weights: model.weights.slice(),
  };
}

/** Appraise a single vehicle with the fitted pipeline. */
function appraise(pipeline, spec) {
  const X = buildFeatures([spec], pipeline.encoder);
  const logP = pipeline.model.predictOne(X[0]);
  const price = Math.exp(logP);
  // ± band from test MAE expressed as a relative error
  const rel = pipeline.metrics.test.mae / mean(pipeline.yTestTrue);
  return { price, low: price * (1 - rel), high: price * (1 + rel) };
}

window.CarML = { trainPipeline, appraise, trainTestSplit, mae, r2, rmse, TargetEncoder, RidgeRegression, FEATURE_NAMES };
