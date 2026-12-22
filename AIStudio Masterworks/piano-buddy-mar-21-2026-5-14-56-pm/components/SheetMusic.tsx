
import React, { useMemo } from 'react';
import { Song } from '../types';

interface SheetMusicProps {
    song: Song;
    width: number;
    elapsedTime: number;
    speed: number;
    hitNotes: Set<number>;
    missedNotes: Set<number>;
}

const STAFF_TOP_MARGIN = 40;
const STAFF_LINE_HEIGHT = 12;
const STAFF_HEIGHT = STAFF_LINE_HEIGHT * 4;
const NOTE_HEAD_RX = 8; // Increased width
const NOTE_HEAD_RY = 6; // Increased height
const PIXELS_PER_SECOND = 150; // Controls scroll speed
const NOW_BAR_X = 150; // X position of the "now" line

// Y position for G4 (second line from bottom, our reference point)
const G4_Y_POS = STAFF_TOP_MARGIN + STAFF_LINE_HEIGHT * 3;

// Map note letters to their diatonic step offset from G. Each step is half a line height.
// Positive steps go down, negative steps go up.
const NOTE_LETTER_STEP_MAP: { [key: string]: number } = {
    'C': 4, 'D': 3, 'E': 2, 'F': 1, 'G': 0, 'A': -1, 'B': -2,
};
const NOTE_HAS_SHARP: { [key: string]: boolean } = {
    'C#': true, 'D#': true, 'F#': true, 'G#': true, 'A#': true,
};

const TrebleClef = () => (
    <path
        d="M26.2,85.2c-2.4-4.5-3.1-9.5-2.9-14.8c0.4-8.6,4.6-15.2,11.4-19.9c7.7-5.2,17.8-6.2,25.5-2.7c6.4,2.9,11,8.5,13,15.7c2,7.3-0.5,14.7-6,19.9c-4.6,4.4-10.8,6.8-17.4,6.8c-8.1,0-14.7-3.7-18.9-10.7c-2.1-3.7-3.4-7.8-3.2-12.3c0.4-7.9,4.2-14.1,11.4-17.6c9.4-4.5,20-2.1,27,5.5c3.8,4.1,6.1,9,6.7,14.3c0.8,6.8-1.5,13.2-6.2,18.2c-6.8,7.2-16.2,11.2-26.8,10.7c-9.2-0.4-17.3-4.8-22.8-11.8c-4-5-6.3-11.1-6.3-17.6c0-7.8,3.1-15.1,8.5-20.8c5.4-5.7,12.6-9.1,20.5-10.3c10.4-1.5,20.3,2.2,27.2,9.3"
        fill="none"
        stroke="white"
        strokeWidth="2.5"
        transform="translate(-25, -42) scale(0.8)"
    />
);

const SheetMusicNote = React.memo(({ note, isHit, isMissed }: { note: any, isHit: boolean, isMissed: boolean }) => {
    const noteName = note.name.slice(0, -1);
    const noteLetter = noteName.charAt(0);
    const octave = parseInt(note.name.slice(-1), 10);
    
    const stepOffset = NOTE_LETTER_STEP_MAP[noteLetter];
    const octaveDiff = octave - 4; // Relative to octave 4 (where G4 is)
    const totalStepsFromG4 = stepOffset - (octaveDiff * 7);

    const y = G4_Y_POS + totalStepsFromG4 * (STAFF_LINE_HEIGHT / 2);
    const x = (note.time * PIXELS_PER_SECOND) + NOW_BAR_X;
    
    const hasSharp = NOTE_HAS_SHARP[noteName];
    // Stem points down if note is on or above the middle line (B4), up otherwise.
    const isStemUp = y > G4_Y_POS + (NOTE_LETTER_STEP_MAP['B'] * (STAFF_LINE_HEIGHT / 2));
    const stemHeight = 35;

    const ledgerLines = [];
    // A note is on a line if its step count from a known line-note (G4) is even.
    if (totalStepsFromG4 % 2 === 0) { 
        if (totalStepsFromG4 > 2) { // Notes below the staff (E4 is at step 2)
            for (let i = 4; i <= totalStepsFromG4; i += 2) {
                const lineY = G4_Y_POS + i * (STAFF_LINE_HEIGHT / 2);
                ledgerLines.push(lineY);
            }
        } else if (totalStepsFromG4 < -6) { // Notes above the staff (F5 is at step -6)
            for (let i = -8; i >= totalStepsFromG4; i -= 2) {
                const lineY = G4_Y_POS + i * (STAFF_LINE_HEIGHT / 2);
                ledgerLines.push(lineY);
            }
        }
    }

    let className = 'transition-all duration-300';
    if (isHit) className += ' note-hit';
    if (isMissed) className += ' note-missed';

    return (
        <g className={className} style={{ transformOrigin: `${x}px ${y}px` }}>
            {ledgerLines.map((lineY, idx) => (
                 <line
                    key={`ledger-${idx}`}
                    x1={x - NOTE_HEAD_RX - 4}
                    y1={lineY}
                    x2={x + NOTE_HEAD_RX + 4}
                    y2={lineY}
                    stroke="currentColor"
                    strokeWidth="1.5"
                    className={isHit ? "text-purple-400" : isMissed ? "text-gray-600" : "text-white"}
                />
            ))}
            {hasSharp && <text x={x - 20} y={y + 5} fill="currentColor" fontSize="20" className={isHit ? "text-purple-400" : isMissed ? "text-gray-600" : "text-white"}>#</text>}
            <ellipse cx={x} cy={y} rx={NOTE_HEAD_RX} ry={NOTE_HEAD_RY} fill="currentColor" className={isHit ? "text-purple-400" : isMissed ? "text-gray-600" : "text-white"} />
            <line 
                x1={x + (isStemUp ? -NOTE_HEAD_RX + 1 : NOTE_HEAD_RX - 1)}
                y1={y}
                x2={x + (isStemUp ? -NOTE_HEAD_RX + 1 : NOTE_HEAD_RX - 1)}
                y2={y + (isStemUp ? -stemHeight : stemHeight)}
                stroke="currentColor"
                strokeWidth="1.5"
                className={isHit ? "text-purple-400" : isMissed ? "text-gray-600" : "text-white"}
            />
        </g>
    );
});

export const SheetMusic: React.FC<SheetMusicProps> = ({ song, width, elapsedTime, speed, hitNotes, missedNotes }) => {
    
    const timeToHit = 3000 / speed; // Time in ms for a note to travel from spawn to hit line
    
    const contentWidth = useMemo(() => {
        if (!song.notes.length) return width;
        const totalDuration = song.notes[song.notes.length - 1].time + song.notes[song.notes.length - 1].duration;
        return totalDuration * PIXELS_PER_SECOND + width; // Add screen width for padding
    }, [song, width]);

    // This is the offset that makes the content scroll.
    // It's timed so a note at time `t` reaches the NOW_BAR_X when the 3D note hits the line.
    const scrollOffset = ((elapsedTime - timeToHit) / 1000) * PIXELS_PER_SECOND;
    const scrollTransform = `translateX(-${scrollOffset}px)`;

    return (
        <svg width={width} height="150" className="absolute top-0 left-0 pointer-events-none">
            <style>{`
                @keyframes shatter {
                    0% { transform: translateY(0) rotate(0deg) scale(1); opacity: 1; }
                    20% { transform: translateY(-10px) rotate(-15deg) scale(1.2); opacity: 1; }
                    100% { transform: translateY(50px) rotate(45deg) scale(0.5); opacity: 0; }
                }
                .note-missed {
                    animation: shatter 0.5s ease-in forwards;
                }
                .note-hit {
                    filter: drop-shadow(0 0 8px rgba(192, 132, 252, 0.9));
                }
            `}</style>
            {/* Defs for gradient on Now bar */}
             <defs>
                <linearGradient id="nowBarGradient" x1="0" x2="0" y1="0" y2="1">
                    <stop offset="0%" stopColor="rgba(192, 132, 252, 0)" />
                    <stop offset="50%" stopColor="rgba(192, 132, 252, 1)" />
                    <stop offset="100%" stopColor="rgba(192, 132, 252, 0)" />
                </linearGradient>
                <filter id="glowBlur" x="-50%" y="-50%" width="200%" height="200%">
                    <feGaussianBlur stdDeviation="4" result="blur" />
                </filter>
            </defs>

            {/* Scrolling Content Group */}
            <g style={{ transform: scrollTransform }}>
                {/* Staff Lines - must be long enough for scrolling */}
                {Array.from({ length: 5 }).map((_, i) => (
                    <line
                        key={i}
                        x1="0"
                        y1={STAFF_TOP_MARGIN + i * STAFF_LINE_HEIGHT}
                        x2={contentWidth}
                        y2={STAFF_TOP_MARGIN + i * STAFF_LINE_HEIGHT}
                        stroke="rgba(255, 255, 255, 0.3)"
                        strokeWidth="1"
                    />
                ))}
                
                <g transform="translateX(30)">
                    <TrebleClef />
                </g>

                {/* Notes */}
                {song.notes.map((note) => (
                    <SheetMusicNote 
                        key={note.id} 
                        note={note} 
                        isHit={hitNotes.has(note.id)} 
                        isMissed={missedNotes.has(note.id)} 
                    />
                ))}
            </g>

            {/* "Now" Bar - stationary */}
            <g>
                <line
                    x1={NOW_BAR_X}
                    y1={STAFF_TOP_MARGIN - 20}
                    x2={NOW_BAR_X}
                    y2={STAFF_TOP_MARGIN + STAFF_HEIGHT + 20}
                    stroke="rgba(192, 132, 252, 0.4)"
                    strokeWidth="8"
                    strokeLinecap="round"
                    filter="url(#glowBlur)"
                />
                <line
                    x1={NOW_BAR_X}
                    y1={STAFF_TOP_MARGIN - 20}
                    x2={NOW_BAR_X}
                    y2={STAFF_TOP_MARGIN + STAFF_HEIGHT + 20}
                    stroke="url(#nowBarGradient)"
                    strokeWidth="3"
                    strokeLinecap="round"
                />
            </g>
        </svg>
    );
};
