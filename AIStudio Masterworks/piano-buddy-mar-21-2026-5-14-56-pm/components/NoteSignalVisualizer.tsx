import React, { useMemo } from 'react';
import { PIANO_KEYS, NOTE_TO_FREQ } from '../constants';

interface NoteSignalVisualizerProps {
  frequencyData: Uint8Array | null;
}

// These should match the audio context settings in useNoteDetection
const SAMPLE_RATE = 44100;
const FFT_SIZE = 4096;

const freqToBin = (freq: number) => Math.round((freq * FFT_SIZE) / SAMPLE_RATE);

const getEnergyForNote = (noteName: string, data: Uint8Array): number => {
  const freq = NOTE_TO_FREQ[noteName];
  if (!freq) return 0;

  const targetBin = freqToBin(freq);
  const binWidth = 5; // Look at the target bin and a wider band on each side

  let energy = 0;
  for (let i = -Math.floor(binWidth / 2); i <= Math.floor(binWidth / 2); i++) {
    energy += data[targetBin + i] || 0;
  }
  
  return (energy / binWidth) / 255; // Return as a value between 0 and 1
};

const SignalBar: React.FC<{ intensity: number; type: 'white' | 'black' }> = React.memo(({ intensity, type }) => {
  const opacity = Math.min(1, intensity * 4); // Amplify for visibility

  if (opacity < 0.1) return null; // Render nothing if signal is too low

  const style: React.CSSProperties = {
    opacity,
    transition: 'opacity 50ms linear',
  };

  if (type === 'white') {
    return (
      <div
        className="h-full w-10 bg-gradient-to-t from-purple-500 to-pink-500 flex-shrink-0"
        style={style}
      />
    );
  } else {
    return (
      <div
        className="h-full w-6 bg-gradient-to-t from-purple-400 to-pink-400 absolute z-10 -translate-x-1/2"
        style={style}
      />
    );
  }
});


export const NoteSignalVisualizer: React.FC<NoteSignalVisualizerProps> = ({ frequencyData }) => {
  const noteIntensities = useMemo(() => {
    if (!frequencyData) {
      return {};
    }
    const intensities: { [key: string]: number } = {};
    for (const key of PIANO_KEYS) {
      intensities[key.name] = getEnergyForNote(key.name, frequencyData);
    }
    return intensities;
  }, [frequencyData]);

  return (
    <div className="w-full h-full relative flex items-start overflow-hidden">
        <div className="relative flex h-full">
            {PIANO_KEYS.filter(k => k.type === 'white').map(note => (
                <SignalBar 
                    key={note.name} 
                    intensity={noteIntensities[note.name] || 0}
                    type="white"
                />
            ))}
            {PIANO_KEYS.map((key, index) => {
                if (key.type === 'black') {
                    const precedingWhiteKeys = PIANO_KEYS.slice(0, index).filter(k => k.type === 'white').length;
                    const leftPosition = `${precedingWhiteKeys * 2.5}rem`;

                    return (
                        <div key={key.name} className="absolute top-0 h-full" style={{left: leftPosition}}>
                            <SignalBar 
                                intensity={noteIntensities[key.name] || 0}
                                type="black"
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