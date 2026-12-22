import React, { useRef, useEffect } from 'react';

interface FrequencyHeatmapProps {
  data: Uint8Array | null;
  isPaused: boolean;
  onTogglePause: () => void;
  threshold?: number;
}

const VISIBLE_BINS = 256; // Only show the lower frequency bins which are more relevant for piano

const PauseIcon = () => (
    <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={2} stroke="currentColor" className="w-5 h-5">
        <path strokeLinecap="round" strokeLinejoin="round" d="M15.75 5.25v13.5m-6-13.5v13.5" />
    </svg>
);

const PlayIcon = () => (
    <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={2} stroke="currentColor" className="w-5 h-5">
        <path strokeLinecap="round" strokeLinejoin="round" d="M5.25 5.653c0-.856.917-1.398 1.667-.986l11.54 6.347a1.125 1.125 0 0 1 0 1.972l-11.54 6.347a1.125 1.125 0 0 1-1.667-.986V5.653Z" />
    </svg>
);

export const FrequencyHeatmap: React.FC<FrequencyHeatmapProps> = ({ data, isPaused, onTogglePause, threshold }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const context = canvas.getContext('2d');
    if (!context) return;

    const { width, height } = canvas;
    
    // Add a decay effect by drawing a semi-transparent rectangle over the existing canvas
    context.fillStyle = 'rgba(31, 41, 55, 0.2)'; // bg-gray-800 with alpha
    context.fillRect(0, 0, width, height);
    
    if (data && !isPaused) {
        const relevantData = data.slice(0, VISIBLE_BINS);
        const bufferLength = relevantData.length;
        const barWidth = width / bufferLength;

        relevantData.forEach((value, i) => {
            if (value === 0) return; // Don't draw empty values
            
            // Apply logarithmic scaling for better visibility of low signals
            const logValue = Math.log1p(value);
            const logMax = Math.log1p(255);
            const normalizedValue = logValue / logMax;

            const barHeight = normalizedValue * height;
            const hue = 240 * (1 - normalizedValue); // From blue (low) to red (high)
            
            context.fillStyle = `hsl(${hue}, 100%, 50%)`;
            context.fillRect(i * barWidth, height - barHeight, barWidth, barHeight);
        });
    }

    if (threshold !== undefined) {
      const y = height - (threshold / 255) * height;
      context.fillStyle = 'rgba(255, 255, 255, 0.3)';
      context.fillRect(0, y, width, 1);
      context.font = '10px sans-serif';
      context.fillStyle = 'rgba(255, 255, 255, 0.5)';
      context.fillText('Note Threshold', 5, y - 5);
    }

  }, [data, isPaused, threshold]);

  return (
    <div className="relative w-full h-24 bg-gray-800 bg-opacity-70 p-2 mt-4 rounded-lg shadow-inner">
      <canvas ref={canvasRef} width="1000" height="80" className="w-full h-full rounded-md"></canvas>
      <div className="absolute bottom-2 right-3 flex items-center gap-2 text-xs text-gray-400">
        <span>Mic Receiving</span>
        <button 
          onClick={onTogglePause} 
          className="p-1 rounded-full bg-gray-700 hover:bg-gray-600 text-white transition-colors focus:outline-none focus:ring-2 focus:ring-purple-500"
          aria-label={isPaused ? "Unpause microphone" : "Pause microphone"}
        >
          {isPaused ? <PlayIcon/> : <PauseIcon/>}
        </button>
      </div>
    </div>
  );
};