
import React, { useMemo } from 'react';
import { PIANO_KEYS } from '../constants';

interface PianoKeyboardProps {
  activeKeys: Set<string>;
  autopilotKeys?: Set<string>;
  onPlayNote: (note: string) => void;
  onStopNote: (note: string) => void;
}

const WhiteKey: React.FC<{ 
    noteName: string, 
    onNoteStart: (name: string) => void, 
    onNoteStop: (name: string) => void, 
    isActive: boolean,
    isAutopilot: boolean 
}> = ({ noteName, onNoteStart, onNoteStop, isActive, isAutopilot }) => {
  
  let bgClass = 'bg-white';
  if (isActive) bgClass = 'bg-purple-300';
  else if (isAutopilot) bgClass = 'bg-blue-300';

  return (
    <div
      className={`h-32 w-10 border-2 border-gray-700 rounded-b-md transform transition-transform duration-100 flex-shrink-0 ${bgClass} ${isActive || isAutopilot ? 'scale-95' : ''}`}
      onMouseDown={() => onNoteStart(noteName)}
      onMouseUp={() => onNoteStop(noteName)}
      onMouseLeave={() => onNoteStop(noteName)}
      onTouchStart={(e) => { e.preventDefault(); onNoteStart(noteName); }}
      onTouchEnd={() => onNoteStop(noteName)}
    />
  );
};

const BlackKey: React.FC<{ 
    noteName: string, 
    onNoteStart: (name: string) => void, 
    onNoteStop: (name: string) => void, 
    isActive: boolean,
    isAutopilot: boolean
}> = ({ noteName, onNoteStart, onNoteStop, isActive, isAutopilot }) => {
  const handleInteractionStart = (e: React.MouseEvent | React.TouchEvent) => {
    e.preventDefault();
    e.stopPropagation();
    onNoteStart(noteName);
  };
  const handleInteractionStop = (e: React.MouseEvent | React.TouchEvent) => {
    e.preventDefault();
    e.stopPropagation();
    onNoteStop(noteName);
  }

  let bgClass = 'bg-gray-800 border-gray-800';
  if (isActive) bgClass = 'bg-purple-500 border-purple-500';
  else if (isAutopilot) bgClass = 'bg-blue-500 border-blue-500';

  return (
    <div
      className={`h-20 w-6 border-2 rounded-b-md absolute z-10 transform transition-transform duration-100 -translate-x-1/2 ${bgClass} ${isActive || isAutopilot ? 'scale-95' : ''}`}
      onMouseDown={handleInteractionStart}
      onMouseUp={handleInteractionStop}
      onMouseLeave={handleInteractionStop}
      onTouchStart={handleInteractionStart}
      onTouchEnd={handleInteractionStop}
    />
  );
};

export const PianoKeyboard: React.FC<PianoKeyboardProps> = ({ activeKeys, autopilotKeys = new Set(), onPlayNote, onStopNote }) => {
  // Manual keys state to visually show press when user clicks
  const [manualActiveKeys, setManualActiveKeys] = React.useState<Set<string>>(new Set());

  const handleNoteStart = (noteName: string) => {
    onPlayNote(noteName);
    setManualActiveKeys(prev => new Set(prev).add(noteName));
  };

  const handleNoteStop = (noteName: string) => {
    onStopNote(noteName);
    setManualActiveKeys(prev => {
      const newSet = new Set(prev);
      newSet.delete(noteName);
      return newSet;
    });
  };

  const combinedActiveKeys = useMemo(() => {
    return new Set([...activeKeys, ...manualActiveKeys]);
  }, [activeKeys, manualActiveKeys]);

  return (
    <div className="w-full h-full relative select-none flex items-start">
        <div className="relative flex h-full">
            {PIANO_KEYS.filter(k => k.type === 'white').map(note => (
                <WhiteKey 
                    key={note.name}
                    noteName={note.name}
                    onNoteStart={handleNoteStart}
                    onNoteStop={handleNoteStop}
                    isActive={combinedActiveKeys.has(note.name)}
                    isAutopilot={autopilotKeys.has(note.name)}
                />
            ))}
            {PIANO_KEYS.map((key, index) => {
                if (key.type === 'black') {
                    const precedingWhiteKeys = PIANO_KEYS.slice(0, index).filter(k => k.type === 'white').length;
                    const leftPosition = `${precedingWhiteKeys * 2.5}rem`;
                    return (
                        <div key={key.name} className="absolute top-0 h-0" style={{left: leftPosition}}>
                            <BlackKey 
                                noteName={key.name}
                                onNoteStart={handleNoteStart}
                                onNoteStop={handleNoteStop}
                                isActive={combinedActiveKeys.has(key.name)}
                                isAutopilot={autopilotKeys.has(key.name)}
                            />
                        </div>
                    );
                }
                return null;
            })}
        </div>
    </div>
  );
};
