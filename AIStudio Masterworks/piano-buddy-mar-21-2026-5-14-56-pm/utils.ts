import { PIANO_KEYS } from './constants';

export const getNotePositioning = (noteName: string) => {
    const whiteKeyWidth = 2.5; // w-10, 2.5rem
    const blackKeyWidth = 1.5; // w-6, 1.5rem

    let whiteKeyIndex = 0;
    
    for (const key of PIANO_KEYS) {
        if (key.name === noteName) break;
        if (key.type === 'white') {
            whiteKeyIndex++;
        }
    }

    const key = PIANO_KEYS.find(k => k.name === noteName);
    if (!key) return { left: 0, width: 0 };
    
    if (key.type === 'white') {
        return {
            left: whiteKeyIndex * whiteKeyWidth,
            width: whiteKeyWidth,
        };
    } else {
        // For black keys, find previous white key and center on its edge
        const precedingWhiteKeys = PIANO_KEYS.slice(0, PIANO_KEYS.indexOf(key)).filter(k => k.type === 'white').length;
        return {
            left: precedingWhiteKeys * whiteKeyWidth - (blackKeyWidth / 2),
            width: blackKeyWidth,
        };
    }
}
