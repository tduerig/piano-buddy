import React, { useEffect } from 'react';
import { getNotePositioning } from '../utils';

interface DetectionFlashProps {
  noteName: string;
  onComplete: () => void;
}

const DURATION = 500; // ms

export const DetectionFlash: React.FC<DetectionFlashProps> = ({ noteName, onComplete }) => {
  useEffect(() => {
    const timer = setTimeout(onComplete, DURATION);
    return () => clearTimeout(timer);
  }, [onComplete]);

  const { left, width } = getNotePositioning(noteName);
  if (width === 0) return null;

  const style: React.CSSProperties = {
    left: `${left}rem`,
    width: `${width}rem`,
    bottom: '138px', // Start right above the piano keyboard (128px height + 10px buffer)
    animation: `flash-up ${DURATION}ms ease-out forwards`,
    pointerEvents: 'none',
  };

  return <div className="absolute h-32 bg-gradient-to-t from-purple-400 via-purple-400 to-transparent opacity-0 z-20" style={style} />;
};