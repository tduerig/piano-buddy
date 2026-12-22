import React, { useRef, useEffect } from 'react';

type RawDetection = { note: string; time: number; score: number };

interface RecordedSpectrogramProps {
    frequencyFrames: Uint8Array[];
    detections: RawDetection[];
    duration: number; // in ms
}

const COLOR_MAP = [
    [31, 41, 55],    // bg-gray-800
    [75, 85, 99],    // bg-gray-600
    [100, 116, 139], // bg-slate-500
    [167, 139, 250], // purple-400
    [244, 114, 182], // pink-400
    [251, 191, 36],  // amber-400
    [255, 255, 255]   // white
];

const getColor = (value: number) => {
    value = Math.min(1, Math.max(0, value));
    const scaledValue = value * (COLOR_MAP.length - 1);
    const index = Math.floor(scaledValue);
    const fraction = scaledValue - index;

    if (index >= COLOR_MAP.length - 1) {
        return `rgb(${COLOR_MAP[COLOR_MAP.length - 1].join(',')})`;
    }

    const c1 = COLOR_MAP[index];
    const c2 = COLOR_MAP[index + 1];
    const r = c1[0] + (c2[0] - c1[0]) * fraction;
    const g = c1[1] + (c2[1] - c1[1]) * fraction;
    const b = c1[2] + (c2[2] - c1[2]) * fraction;
    return `rgb(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)})`;
}

const VISIBLE_BINS = 1024; // Use more bins for a more detailed vertical axis

export const RecordedSpectrogram: React.FC<RecordedSpectrogramProps> = ({ frequencyFrames, detections, duration }) => {
    const canvasRef = useRef<HTMLCanvasElement>(null);

    // Draw the spectrogram background
    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas || frequencyFrames.length === 0) return;
        
        const context = canvas.getContext('2d');
        if (!context) return;
        
        const { width, height } = canvas;
        context.clearRect(0, 0, width, height);
        context.fillStyle = 'rgb(31, 41, 55)'; // bg-gray-800
        context.fillRect(0, 0, width, height);
        
        const timeStep = width / frequencyFrames.length;
        const logMax = Math.log10(VISIBLE_BINS);

        for (let t = 0; t < frequencyFrames.length; t++) {
            const frameData = frequencyFrames[t];
            const x = t * timeStep;

            for (let y = 0; y < height; y++) {
                // Map linear y-coordinate to logarithmic frequency bin
                const logY = (1 - y / height) * logMax;
                const binIndex = Math.floor(Math.pow(10, logY));
                
                if (binIndex < VISIBLE_BINS) {
                    const value = (frameData[binIndex] || 0) / 255;
                     if (value > 0.1) { // Optimization
                        const logValue = Math.log1p(value) / Math.log1p(2);
                        context.fillStyle = getColor(logValue);
                        context.fillRect(x, y, timeStep + 1, 1);
                     }
                }
            }
        }

        // Draw detection markers on top
        if (detections.length > 0) {
            const firstDetectionTime = frequencyFrames.length > 0 ? detections.reduce((min, d) => Math.min(min, d.time), Infinity) : 0;
            
            context.strokeStyle = 'rgba(50, 255, 50, 0.7)';
            context.lineWidth = 2;

            detections.forEach(detection => {
                const timeOffset = detection.time - firstDetectionTime;
                const detectionX = (timeOffset / duration) * width;
                if (detectionX >= 0 && detectionX <= width) {
                    context.beginPath();
                    context.moveTo(detectionX, 0);
                    context.lineTo(detectionX, height);
                    context.stroke();
                }
            });
        }

    }, [frequencyFrames, detections, duration]);
    
    return (
        <div className="w-full h-40 bg-gray-900 rounded-lg overflow-hidden relative">
            <canvas ref={canvasRef} width="1000" height="160" className="w-full h-full" />
            <div className="absolute top-1 right-2 text-xs text-gray-400 pointer-events-none">
                <span className="w-2 h-2 inline-block bg-green-400 mr-1 rounded-full"></span> Detected Notes
            </div>
        </div>
    );
}