
import React, { useRef, useEffect } from 'react';

interface SpectrogramProps {
  frequencyData: Uint8Array | null;
}

const COLOR_MAP = [
    [0, 0, 0],       // Black
    [20, 0, 50],     // Dark Purple
    [60, 0, 100],    // Deep Purple
    [100, 50, 200],  // Purple
    [0, 255, 255],   // Cyan
    [255, 255, 255]  // White
];

// Helper to interpolate colors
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

export const Spectrogram: React.FC<SpectrogramProps> = ({ frequencyData }) => {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const canvasWidth = 1000;
    const canvasHeight = 400; 
    const NUM_BINS_TO_VISUALIZE = 1024;

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;

        const context = canvas.getContext('2d');
        if (!context) return;
        
        // Move existing content UP (away from piano keys in perspective)
        context.globalCompositeOperation = 'copy';
        context.drawImage(canvas, 0, -2); // Speed up the scroll slightly
        context.globalCompositeOperation = 'source-over';
        
        if (frequencyData) {
            // Draw new line at the BOTTOM
            const logMax = Math.log10(NUM_BINS_TO_VISUALIZE);
            const y = canvas.height - 2;

            for (let x = 0; x < canvas.width; x++) {
                const logX = (x / canvas.width) * logMax;
                const binIndex = Math.floor(Math.pow(10, logX));

                if (binIndex < frequencyData.length) {
                    const value = frequencyData[binIndex] / 255;
                    const logValue = Math.log1p(value * 2) / Math.log1p(3);
                    context.fillStyle = getColor(logValue);
                    context.fillRect(x, y, 1, 2);
                }
            }
        }
    }, [frequencyData]);

    return (
        <div 
          className="w-full h-full"
          style={{
            transform: 'perspective(1000px) rotateX(45deg) scaleY(2)',
            transformOrigin: 'bottom center',
            opacity: 0.6
          }}
        >
            <canvas 
                ref={canvasRef} 
                width={canvasWidth} 
                height={canvasHeight}
                className="w-full h-full"
            />
        </div>
    );
};
