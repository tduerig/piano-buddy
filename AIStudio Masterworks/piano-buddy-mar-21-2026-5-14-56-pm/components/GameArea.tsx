
import React, { useMemo, useEffect, useState } from 'react';
import { Note as NoteType, HitFeedback } from '../types';
import { PIANO_KEYS } from '../constants';
import { getNotePositioning } from '../utils';

const NOTE_COLORS = [
  'bg-cyan-400', 'bg-pink-400', 'bg-green-400', 'bg-yellow-400', 
  'bg-red-400', 'bg-indigo-400', 'bg-orange-400'
];

interface NoteProps {
  note: NoteType;
  speed: number;
  isHit: boolean;
}

const Note: React.FC<NoteProps> = React.memo(({ note, speed, isHit }) => {
  const { left, width } = getNotePositioning(note.name);
  if (width === 0) return null;

  // The time it takes for the note to reach the hit line.
  const timeToHit = 3000 / speed;
  // Hit point is at 85% of total duration in keyframes.
  const totalDurationMs = timeToHit / 0.85; 
  const height = Math.max(20, note.duration * 100);
  
  const colorIndex = PIANO_KEYS.findIndex(k => k.name.startsWith(note.name.slice(0, -1)));
  const color = NOTE_COLORS[colorIndex % NOTE_COLORS.length];

  const style: React.CSSProperties = {
    left: `${left}rem`,
    width: `${width}rem`,
    height: `${height}px`,
    top: 'calc(100% - 190px)', // Hit Line Position (matches line in parent)
    transformOrigin: 'center bottom', 
    animation: `fall-linear ${totalDurationMs}ms linear`,
    animationFillMode: 'forwards',
  };
  
  return (
    <div
      id={`note-${note.id}`}
      className={`absolute rounded-md border border-black/30 transition-opacity duration-300 ${isHit ? 'opacity-40' : ''} ${color}`}
      style={style}
    />
  );
});

interface FeedbackEffectProps {
    noteName: string;
    label: string;
    diff: number;
}

const FeedbackEffect: React.FC<FeedbackEffectProps> = ({ noteName, label, diff }) => {
    const { left, width } = getNotePositioning(noteName);
    
    // Position text centered on the key, just above the hit line
    const style: React.CSSProperties = {
        left: `calc(${left}rem + ${width}rem / 2)`,
        bottom: '200px', // Slightly above the hit line (190px)
        transform: 'translateX(-50%)',
    };

    let animationClass = '';
    let colorClass = '';
    
    if (label.includes('Perfect')) {
        animationClass = 'animate-pop-up-big';
        colorClass = 'text-green-400 drop-shadow-[0_0_15px_rgba(74,222,128,0.8)] text-5xl font-black italic';
    } else if (label.includes('Early')) {
        animationClass = 'animate-float-up';
        colorClass = 'text-yellow-400 text-3xl font-bold drop-shadow-md';
    } else if (label.includes('Late')) {
        animationClass = 'animate-float-up';
        colorClass = 'text-orange-500 text-3xl font-bold drop-shadow-md';
    } else if (label.includes('Miss')) {
        animationClass = 'animate-drop-fade';
        colorClass = 'text-red-500 text-2xl font-bold drop-shadow-md';
    }

    // Explicit text shadow for better legibility against game bg
    const textShadowStyle = { textShadow: '2px 2px 0px rgba(0,0,0,0.6)' };

    return (
        <div className={`absolute z-50 pointer-events-none whitespace-nowrap flex flex-col items-center ${animationClass} ${colorClass}`} style={{...style, ...textShadowStyle}}>
            <span>{label}</span>
            {!label.includes('Perfect') && !label.includes('Miss') && (
                <span className="text-sm text-white font-mono mt-[-5px] opacity-90 tracking-widest">{Math.round(diff)}ms</span>
            )}
        </div>
    );
};

interface GameAreaProps {
  notes: NoteType[];
  speed: number;
  hitNotes: Set<number>;
  hitFeedback?: Map<number, HitFeedback>;
}

export const GameArea: React.FC<GameAreaProps> = ({ notes, speed, hitNotes, hitFeedback }) => {
  const now = performance.now();
  const [activeFeedback, setActiveFeedback] = useState<Array<{ id: number; noteName: string; feedback: HitFeedback }>>([]);
  const [isHitFlash, setIsHitFlash] = useState(false);

  // Sync active feedback with the latest map from engine
  useEffect(() => {
    if (!hitFeedback) return;
    
    // We iterate the notes to find new feedback for them
    const newFeedbacks: Array<{ id: number; noteName: string; feedback: HitFeedback }> = [];
    
    // Get note name for each feedback ID
    hitFeedback.forEach((fb, id) => {
        const note = notes.find(n => n.id === id);
        if (note) {
            newFeedbacks.push({ id, noteName: note.name, feedback: fb });
        }
    });

    // We only want to add feedback that we haven't rendered yet, or just render what's in the map.
    // Since the map accumulates, we filter by timestamp relative to now to only show recent ones.
    const recentFeedbacks = newFeedbacks.filter(item => {
        // Assume feedback.id is the timestamp
        return performance.now() - item.feedback.id < 1000; 
    });

    setActiveFeedback(recentFeedbacks);
    
    // Check if we have a recent positive hit to flash the line
    const hasRecentHit = recentFeedbacks.some(f => 
        (f.feedback.label.includes('Perfect') || f.feedback.label.includes('Early') || f.feedback.label.includes('Late'))
        && (performance.now() - f.feedback.id < 150) // Only flash on NEW hits
    );

    if (hasRecentHit && !isHitFlash) {
        setIsHitFlash(true);
        setTimeout(() => setIsHitFlash(false), 150);
    }
  }, [hitFeedback, notes]);

  return (
    <div className="absolute top-0 left-4 right-4 h-full pointer-events-none">
      <style>{`
        @keyframes fall-linear {
          0% { transform: translateY(-90vh); opacity: 0.5; }
          10% { opacity: 1; }
          85% { transform: translateY(0); opacity: 1; }
          100% { transform: translateY(100px); opacity: 0; }
        }
        @keyframes pop-up-big {
          0% { transform: translateX(-50%) scale(0.5); opacity: 0; }
          20% { transform: translateX(-50%) scale(1.5); opacity: 1; }
          40% { transform: translateX(-50%) scale(1.2) rotate(-5deg); opacity: 1; }
          60% { transform: translateX(-50%) scale(1.2) rotate(5deg); opacity: 1; }
          100% { transform: translateX(-50%) translateY(-100px) scale(1); opacity: 0; }
        }
        @keyframes float-up {
          0% { transform: translateX(-50%) translateY(0); opacity: 0; }
          20% { transform: translateX(-50%) translateY(-20px); opacity: 1; }
          100% { transform: translateX(-50%) translateY(-80px); opacity: 0; }
        }
        @keyframes drop-fade {
            0% { transform: translateX(-50%) translateY(0); opacity: 0; }
            20% { transform: translateX(-50%) translateY(0); opacity: 1; }
            100% { transform: translateX(-50%) translateY(50px); opacity: 0; }
        }

        .animate-pop-up-big {
            animation: pop-up-big 0.8s cubic-bezier(0.175, 0.885, 0.32, 1.275) forwards;
        }
        .animate-float-up {
            animation: float-up 0.8s ease-out forwards;
        }
        .animate-drop-fade {
            animation: drop-fade 0.6s ease-in forwards;
        }
      `}</style>
      
       {/* Visual Hit Line */}
       <div 
          className={`absolute w-full h-1 z-10 transition-all duration-75 ${isHitFlash ? 'bg-white shadow-[0_0_30px_rgba(255,255,255,1)] scale-y-[3]' : 'bg-purple-500 shadow-[0_0_15px_rgba(168,85,247,0.9)]'}`}
          style={{top: 'calc(100% - 190px)'}}
       />
       
       {/* Notes */}
      {notes.map((note) => {
        return now >= note.startTime ? (
            <Note 
                key={note.id} 
                note={note} 
                speed={speed} 
                isHit={hitNotes.has(note.id)} 
            />
        ) : null
      })}
      
      {/* Feedback Overlay */}
      {activeFeedback.map((item) => (
          <FeedbackEffect 
            key={`${item.id}-${item.feedback.id}`} // Force re-render if timestamp updates
            noteName={item.noteName}
            label={item.feedback.label}
            diff={item.feedback.diff}
          />
      ))}
    </div>
  );
};
