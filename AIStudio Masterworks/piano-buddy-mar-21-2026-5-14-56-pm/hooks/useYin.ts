// YIN algorithm implementation based on the paper "YIN, a fundamental frequency estimator for speech and music" by Alain de Cheveigné and Hideki Kawahara.

export interface YinResult {
    frequency: number;
    probability: number;
}

export function yin(buffer: Float32Array, sampleRate: number, threshold: number = 0.10): YinResult | null {
    const bufferSize = buffer.length;
    const yinBuffer = new Float32Array(Math.floor(bufferSize / 2));
    let probability = 0;
    let tau: number;

    // Step 1 & 2: Difference function and cumulative mean normalization
    let runningSum = 0;
    yinBuffer[0] = 1;
    for (tau = 1; tau < yinBuffer.length; tau++) {
        let squaredDifference = 0;
        for (let i = 0; i < yinBuffer.length; i++) {
            const delta = buffer[i] - buffer[i + tau];
            squaredDifference += delta * delta;
        }
        runningSum += squaredDifference;
        yinBuffer[tau] = squaredDifference * tau / (runningSum || 1);
    }

    // Step 3: Absolute threshold
    let tauEstimate = -1;
    for (tau = 2; tau < yinBuffer.length; tau++) {
        if (yinBuffer[tau] < threshold) {
            tauEstimate = tau;
            while (tau + 1 < yinBuffer.length && yinBuffer[tau + 1] < yinBuffer[tau]) {
                tauEstimate = tau + 1;
                tau++;
            }
            probability = 1 - yinBuffer[tauEstimate];
            break;
        }
    }
    
    // If no good dip found, find the best guess
    if (tauEstimate === -1) {
        let min = Infinity;
        for (tau = 2; tau < yinBuffer.length; tau++) {
            if (yinBuffer[tau] < min) {
                min = yinBuffer[tau];
                tauEstimate = tau;
            }
        }
        probability = 1 - min;
    }

    // Step 4: Parabolic interpolation for better accuracy
    let betterTau: number;
    if (tauEstimate > 0 && tauEstimate < yinBuffer.length - 1) {
        const y0 = yinBuffer[tauEstimate - 1];
        const y1 = yinBuffer[tauEstimate];
        const y2 = yinBuffer[tauEstimate + 1];
        const a = (y0 + y2 - 2 * y1) / 2;
        const b = (y2 - y0) / 2;
        if (a !== 0) {
            betterTau = tauEstimate - b / (2 * a);
        } else {
            betterTau = tauEstimate;
        }
    } else {
        betterTau = tauEstimate;
    }

    if (betterTau === 0) return null;

    return {
        frequency: sampleRate / betterTau,
        probability: probability,
    };
}
