import React, { useState, useEffect, useRef } from 'react';

interface ScoreDisplayProps {
  score: number;
  multiplier: number;
  streak: number;
  hitNotesCount: number;
}

export const ScoreDisplay: React.FC<ScoreDisplayProps> = ({ score, multiplier, streak, hitNotesCount }) => {
  const [isMultiplierAnimating, setIsMultiplierAnimating] = useState(false);
  const prevMultiplierRef = useRef(multiplier);

  useEffect(() => {
    if (multiplier > prevMultiplierRef.current) {
      setIsMultiplierAnimating(true);
      const timer = setTimeout(() => setIsMultiplierAnimating(false), 300); // Animation duration
      return () => clearTimeout(timer);
    }
    prevMultiplierRef.current = multiplier;
  }, [multiplier]);

  return (
    <div className="w-full bg-gray-800 bg-opacity-70 p-3 mb-4 rounded-lg flex justify-around text-center shadow-md">
      <div>
        <span className="text-sm font-semibold text-gray-400 uppercase tracking-wider">Score</span>
        <p className="text-2xl font-bold text-purple-300">{score}</p>
      </div>
      <div>
        <span className="text-sm font-semibold text-gray-400 uppercase tracking-wider">Multiplier</span>
        <p className={`text-2xl font-bold text-purple-300 transition-transform duration-300 ${isMultiplierAnimating ? 'animate-pulse-multiplier' : ''}`}>
          x{multiplier}
        </p>
      </div>
      <div>
        <span className="text-sm font-semibold text-gray-400 uppercase tracking-wider">Streak</span>
        <p className="text-2xl font-bold text-purple-300">{streak}</p>
      </div>
      <div>
        <span className="text-sm font-semibold text-gray-400 uppercase tracking-wider">Notes Hit</span>
        <p className="text-2xl font-bold text-purple-300">{hitNotesCount}</p>
      </div>
    </div>
  );
};