/** Owned scalar keys, constant outside their time range. Monotone is shape-preserving PCHIP, C1 at interior keys. */
export function createScalarCurve3D(keys, options = {}) {
    const mode = options.interpolation ?? 'linear';
    if (!['linear', 'monotone'].includes(mode))
        throw new Error('Invalid scalar interpolation');
    if (!Array.isArray(keys) || !keys.length)
        throw new Error('Scalar curve needs keys');
    const x = [], y = [];
    for (const point of keys) {
        if (!Array.isArray(point) || point.length !== 2 || point.some(v => !Number.isFinite(v)))
            throw new Error('Scalar curve keys need finite time/value pairs');
        if (x.length && point[0] <= x[x.length - 1])
            throw new Error('Scalar curve times must increase');
        x.push(point[0]);
        y.push(point[1]);
    }
    const n = x.length, h = [], d = [], m = new Array(n).fill(0);
    for (let i = 0; i < n - 1; i++) {
        h.push(x[i + 1] - x[i]);
        d.push((y[i + 1] - y[i]) / h[i]);
        if (!Number.isFinite(h[i]) || !Number.isFinite(d[i]))
            throw new Error('Scalar curve arithmetic overflow');
    }
    if (n === 2)
        m[0] = m[1] = d[0];
    else if (n > 2 && mode === 'monotone') {
        for (let i = 1; i < n - 1; i++) {
            if (Math.sign(d[i - 1]) !== Math.sign(d[i]) || d[i] === 0 || d[i - 1] === 0)
                continue;
            const sum = h[i - 1] + h[i];
            const w = (2 * (h[i] / sum) + h[i - 1] / sum) / 3;
            m[i] = 1 / (w / d[i - 1] + (1 - w) / d[i]);
        }
        const edge = (a, b, ha, hb) => {
            const ratio = ha / (ha + hb);
            const slope = (1 + ratio) * a - ratio * b;
            if (Math.sign(slope) !== Math.sign(a))
                return 0;
            return Math.sign(a) !== Math.sign(b) && Math.abs(slope) > 3 * Math.abs(a) ? 3 * a : slope;
        };
        m[0] = edge(d[0], d[1], h[0], h[1]);
        m[n - 1] = edge(d[n - 2], d[n - 3], h[n - 2], h[n - 3]);
        if (m.some(v => !Number.isFinite(v)))
            throw new Error('Scalar curve tangent overflow');
    }
    function evaluate(time, derivative) {
        if (!Number.isFinite(time))
            throw new Error('Scalar curve time must be finite');
        if (n === 1 || time < x[0] || time > x[n - 1])
            return derivative ? 0 : y[time <= x[0] ? 0 : n - 1];
        let low = 0, high = n - 2;
        while (low < high) {
            const mid = Math.floor((low + high) / 2);
            if (time > x[mid + 1])
                low = mid + 1;
            else
                high = mid;
        }
        const i = low, u = (time - x[i]) / h[i];
        if (mode === 'linear')
            return derivative ? d[i] : (1 - u) * y[i] + u * y[i + 1];
        // Hermite expressed as a local value delta to avoid cancellation from large common offsets.
        const delta = y[i + 1] - y[i], a = h[i] * m[i], b = h[i] * m[i + 1];
        const result = derivative
            ? ((6 * u - 6 * u * u) * delta + (3 * u * u - 4 * u + 1) * a + (3 * u * u - 2 * u) * b) / h[i]
            : y[i] + (3 * u * u - 2 * u * u * u) * delta + (u * u * u - 2 * u * u + u) * a + (u * u * u - u * u) * b;
        if (!Number.isFinite(result))
            throw new Error('Scalar curve sample overflow');
        return result;
    }
    return { valueAt: time => evaluate(time, false), derivativeAt: time => evaluate(time, true) };
}
