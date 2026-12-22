import { Song } from './types';

const generatePianoKeysAndFrequenciesRange = (startNote: string, endNote: string) => {
    const noteOrderWithOctave = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
    const noteMidiMap: { [key: string]: number } = { 'C': 0, 'C#': 1, 'D': 2, 'D#': 3, 'E': 4, 'F': 5, 'F#': 6, 'G': 7, 'G#': 8, 'A': 9, 'A#': 10, 'B': 11 };
    
    const allNotes: string[] = [];
    for (let octave = 0; octave < 9; octave++) {
        for(const n of noteOrderWithOctave) {
            allNotes.push(`${n}${octave}`);
        }
    }

    const startIndex = allNotes.indexOf(startNote);
    const endIndex = allNotes.indexOf(endNote);

    if (startIndex === -1 || endIndex === -1) {
        throw new Error("Invalid start or end note for piano key generation.");
    }

    const noteNamesInRange = allNotes.slice(startIndex, endIndex + 1);

    const keys: { name: string; type: 'white' | 'black' }[] = [];
    const freqs: { [key: string]: number } = {};

    for (const noteName of noteNamesInRange) {
        const note = noteName.replace(/[0-9]/g, '');
        const octave = parseInt(noteName.replace(/[^0-9]/g, ''), 10);
        
        keys.push({
            name: noteName,
            type: note.includes('#') ? 'black' : 'white',
        });

        const midiNumber = 12 * (octave + 1) + noteMidiMap[note];
        const frequency = 440 * Math.pow(2, (midiNumber - 69) / 12);
        freqs[noteName] = frequency;
    }
    
    return { keys, freqs };
};

const { keys, freqs } = generatePianoKeysAndFrequenciesRange('C3', 'C6');

export const PIANO_KEYS = keys;
export const NOTE_TO_FREQ = freqs;

export const TWINKLE_TWINKLE: Song = {
  name: 'Twinkle Twinkle Little Star',
  notes: [
    { name: 'C4', time: 0, duration: 0.5 },
    { name: 'C4', time: 0.5, duration: 0.5 },
    { name: 'G4', time: 1, duration: 0.5 },
    { name: 'G4', time: 1.5, duration: 0.5 },
    { name: 'A4', time: 2, duration: 0.5 },
    { name: 'A4', time: 2.5, duration: 0.5 },
    { name: 'G4', time: 3, duration: 1 },
    { name: 'F4', time: 4, duration: 0.5 },
    { name: 'F4', time: 4.5, duration: 0.5 },
    { name: 'E4', time: 5, duration: 0.5 },
    { name: 'E4', time: 5.5, duration: 0.5 },
    { name: 'D4', time: 6, duration: 0.5 },
    { name: 'D4', time: 6.5, duration: 0.5 },
    { name: 'C4', time: 7, duration: 1 },
  ],
};

export const HAPPY_BIRTHDAY: Song = {
    name: 'Happy Birthday',
    notes: [
      { name: 'C4', time: 0.5, duration: 0.25 },
      { name: 'C4', time: 0.75, duration: 0.5 },
      { name: 'D4', time: 1.25, duration: 0.5 },
      { name: 'C4', time: 1.75, duration: 0.5 },
      { name: 'F4', time: 2.25, duration: 0.5 },
      { name: 'E4', time: 2.75, duration: 1 },
      
      { name: 'C4', time: 4.25, duration: 0.25 },
      { name: 'C4', time: 4.5, duration: 0.5 },
      { name: 'D4', time: 5, duration: 0.5 },
      { name: 'C4', time: 5.5, duration: 0.5 },
      { name: 'G4', time: 6, duration: 0.5 },
      { name: 'F4', time: 6.5, duration: 1 },

      { name: 'C4', time: 8, duration: 0.25 },
      { name: 'C4', time: 8.25, duration: 0.5 },
      { name: 'C5', time: 8.75, duration: 0.5 },
      { name: 'A4', time: 9.25, duration: 0.5 },
      { name: 'F4', time: 9.75, duration: 0.5 },
      { name: 'E4', time: 10.25, duration: 0.5 },
      { name: 'D4', time: 10.75, duration: 1 },

      { name: 'A#4', time: 12.25, duration: 0.25 },
      { name: 'A#4', time: 12.5, duration: 0.5 },
      { name: 'A4', time: 13, duration: 0.5 },
      { name: 'F4', time: 13.5, duration: 0.5 },
      { name: 'G4', time: 14, duration: 0.5 },
      { name: 'F4', time: 14.5, duration: 1 },
    ]
}