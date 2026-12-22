
import React, { useEffect, useState } from 'react';

interface SparklesProps {
  x: number;
  y: number;
  onComplete: () => void;
}

const SPARKLE_COUNT = 10;
const DURATION = 600;

interface Sparkle {
  id: number;
  style: React.CSSProperties;
}

const generateSparkle = (x: number, y: number): Sparkle => {
  const angle = Math.random() * 2 * Math.PI;
  const radius = Math.random() * 30 + 10;
  const scale = Math.random() * 0.5 + 0.5;
  const color = `hsl(${Math.random() * 60 + 240}, 100%, 70%)`; // purple/blue hues

  return {
    id: Math.random(),
    // FIX: Cast style object to React.CSSProperties to allow for custom CSS properties.
    style: {
      position: 'absolute',
      left: x,
      top: y,
      width: '10px',
      height: '10px',
      backgroundColor: color,
      borderRadius: '50%',
      transform: 'scale(0)',
      animation: `sparkle-anim ${DURATION}ms ease-out`,
      '--tx': `${Math.cos(angle) * radius}px`,
      '--ty': `${Math.sin(angle) * radius}px`,
      '--s': scale,
    } as React.CSSProperties,
  };
};

export const Sparkles: React.FC<SparklesProps> = ({ x, y, onComplete }) => {
  const [sparkles, setSparkles] = useState<Sparkle[]>([]);

  useEffect(() => {
    const newSparkles = Array.from({ length: SPARKLE_COUNT }).map(() => generateSparkle(x, y));
    setSparkles(newSparkles);

    const timer = setTimeout(onComplete, DURATION);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [x, y]);

  return (
    <>
      <style>{`
        @keyframes sparkle-anim {
          0% { transform: scale(0); opacity: 1; }
          50% { transform: scale(var(--s)); opacity: 1; }
          100% { transform: translate(var(--tx), var(--ty)) scale(0); opacity: 0; }
        }
      `}</style>
      {sparkles.map(sparkle => (
        <div key={sparkle.id} style={sparkle.style} />
      ))}
    </>
  );
};
