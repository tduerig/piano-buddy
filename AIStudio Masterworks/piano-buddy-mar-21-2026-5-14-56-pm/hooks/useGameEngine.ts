
import { useState, useRef, useCallback, useEffect } from 'react';
import { GameState, Note as NoteType, Song, HitFeedback } from '../types';
import { PIANO_KEYS } from '../constants';

interface UseGameEngineProps {
  activeSong: Song;
  speed: number;
  isAutopilot: boolean;
  startTone: (note: string) => void;
  stopTone: (note: string) => void;
  onSaveScore: (score: number, accuracy: number, durationAccuracy: number) => void;
}

const START_DELAY = 2000; // 2 seconds lead-in time

export const useGameEngine = ({ 
    activeSong, 
    speed, 
    isAutopilot, 
    startTone, 
    stopTone,
    onSaveScore
}: UseGameEngineProps) => {
  const [gameState, setGameState] = useState<GameState>(GameState.Stopped);
  const [notes, setNotes] = useState<NoteType[]>([]);
  const [score, setScore] = useState(0);
  const [multiplier, setMultiplier] = useState(1);
  const [streak, setStreak] = useState(0);
  const [hitNotesCount, setHitNotesCount] = useState(0);
  const [elapsedTime, setElapsedTime] = useState(0);

  const [activeKeys, setActiveKeys] = useState<Set<string>>(new Set());
  const [autopilotKeys, setAutopilotKeys] = useState<Set<string>>(new Set());
  const [hitNotes, setHitNotes] = useState<Set<number>>(new Set());
  const [missedNotes, setMissedNotes] = useState<Set<number>>(new Set());
  const [hitFeedback, setHitFeedback] = useState<Map<number, HitFeedback>>(new Map());
  
  const [flashingNotes, setFlashingNotes] = useState<Array<{id: number, name: string}>>([]);
  const [sparklePosition, setSparklePosition] = useState<{ x: number; y: number } | null>(null);

  const animationFrameRef = useRef<number | null>(null);
  const lastFrameTimeRef = useRef<number>(0);
  const autopilotStateRef = useRef<{ activeNoteIds: Set<number> }>({ activeNoteIds: new Set() });
  
  // Duration tracking
  const activeHitNotesRef = useRef<Map<string, { startTime: number, targetDuration: number, id: number }>>(new Map());
  const durationScoresRef = useRef<number[]>([]);

  // Refs to access latest state inside loop without triggering re-renders
  const loopStateRef = useRef({ 
      gameState, notes, activeKeys, hitNotes, missedNotes, speed, multiplier, isAutopilot, elapsedTime 
  });

  useEffect(() => {
    loopStateRef.current = { gameState, notes, activeKeys, hitNotes, missedNotes, speed, multiplier, isAutopilot, elapsedTime };
  }, [gameState, notes, activeKeys, hitNotes, missedNotes, speed, multiplier, isAutopilot, elapsedTime]);

  const generateLevel = useCallback(() => {
    const timeToHit = 3000 / speed;
    const now = performance.now();
    
    // Sort notes to ensure correct order
    const sortedNotes = [...activeSong.notes].sort((a, b) => a.time - b.time);

    const generatedNotes = sortedNotes.map((note, index) => {
        // We add START_DELAY to the song time so the user has a moment to get ready.
        // The expectedHitTime is when the note should cross the line.
        const expectedHitTime = now + START_DELAY + (note.time * 1000);
        
        return {
          id: index,
          name: note.name,
          time: note.time,
          duration: note.duration,
          startTime: expectedHitTime - timeToHit, // Start animation earlier so it arrives on time
        };
    });
    
    setNotes(generatedNotes);
    return generatedNotes;
  }, [activeSong, speed]);

  const gameLoop = useCallback(() => {
    if (loopStateRef.current.gameState !== GameState.Playing) return;

    const now = performance.now();
    const dt = now - lastFrameTimeRef.current;
    lastFrameTimeRef.current = now;

    const { notes, hitNotes, missedNotes, isAutopilot, elapsedTime } = loopStateRef.current;
    
    setElapsedTime(prev => prev + dt);

    // AUTOPILOT LOGIC
    if (isAutopilot) {
        // Song time needs to account for the start delay.
        // If 1000ms passed, and delay is 2000ms, songTime is -1s (not started).
        // If 2500ms passed, songTime is 0.5s.
        const songTimeSec = (elapsedTime - START_DELAY) / 1000;
        
        activeSong.notes.forEach((note, index) => {
            const start = note.time;
            const end = note.time + note.duration;
            
            // Check if we are in the window
            if (songTimeSec >= start && songTimeSec < end) {
                if (!autopilotStateRef.current.activeNoteIds.has(index)) {
                     startTone(note.name);
                     autopilotStateRef.current.activeNoteIds.add(index);
                     setAutopilotKeys(prev => new Set(prev).add(note.name));
                }
            } else if (songTimeSec >= end) {
                if (autopilotStateRef.current.activeNoteIds.has(index)) {
                    stopTone(note.name);
                    autopilotStateRef.current.activeNoteIds.delete(index);
                    setAutopilotKeys(prev => {
                        const s = new Set(prev);
                        s.delete(note.name);
                        return s;
                    });
                }
            }
        });
    }

    const timeToHit = 3000 / loopStateRef.current.speed;

    notes.forEach(note => {
      if (hitNotes.has(note.id) || missedNotes.has(note.id)) return;

      const expectedHitTime = note.startTime + timeToHit;
      
      // If we are significantly past the hit time, it's a miss
      if (now > expectedHitTime + 300) { 
        setMissedNotes(prev => new Set(prev).add(note.id));
        setStreak(0);
        setMultiplier(1);
        
        setHitFeedback(prev => {
            if (!prev.has(note.id)) {
                 return new Map(prev).set(note.id, { diff: 300, label: "Miss", id: Date.now() });
            }
            return prev;
        });
      }
    });

    if (streak > 10) setMultiplier(2);
    if (streak > 20) setMultiplier(4);
    if (streak > 30) setMultiplier(8);

    // Check for song end
    const lastNote = notes[notes.length - 1];
    if (lastNote && now > lastNote.startTime + timeToHit + (lastNote.duration * 1000) + 2000) {
        handleStop();
        
        // Auto-save logic
        const totalNotes = notes.length;
        const accuracy = totalNotes > 0 ? Math.round((hitNotesCount / totalNotes) * 100) : 0;
        
        // Calculate average duration accuracy
        const totalDurationScore = durationScoresRef.current.reduce((a, b) => a + b, 0);
        // If we hit notes, we average the duration. If missed, it counts as 0 duration match effectively for those notes
        // but here we just average the ones we *did* hit to see quality of play.
        const avgDurationAccuracy = durationScoresRef.current.length > 0 
            ? Math.round((totalDurationScore / durationScoresRef.current.length) * 100) 
            : 0;

        onSaveScore(score, accuracy, avgDurationAccuracy);
    }

    animationFrameRef.current = requestAnimationFrame(gameLoop);
  }, [activeSong, startTone, stopTone, score, hitNotesCount, streak, onSaveScore]);

  const handleStart = () => {
    setScore(0);
    setStreak(0);
    setMultiplier(1);
    setHitNotes(new Set());
    setMissedNotes(new Set());
    setHitFeedback(new Map());
    setHitNotesCount(0);
    setAutopilotKeys(new Set());
    setElapsedTime(0);
    autopilotStateRef.current.activeNoteIds.clear();
    durationScoresRef.current = [];
    activeHitNotesRef.current.clear();
    
    generateLevel();
    
    setGameState(GameState.Playing);
    lastFrameTimeRef.current = performance.now();
    
    animationFrameRef.current = requestAnimationFrame(gameLoop);
  };

  const handleStop = useCallback(() => {
    setGameState(GameState.Stopped);
    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current);
    }
    setAutopilotKeys(new Set());
    
    // Stop all sounds
    PIANO_KEYS.forEach(k => stopTone(k.name));
    autopilotStateRef.current.activeNoteIds.clear();
    activeHitNotesRef.current.clear();
  }, [stopTone]);

  // Hook up the loop effect
  useEffect(() => {
      if (gameState === GameState.Playing) {
          animationFrameRef.current = requestAnimationFrame(gameLoop);
      }
      return () => {
          if (animationFrameRef.current) cancelAnimationFrame(animationFrameRef.current);
      }
  }, [gameState, gameLoop]);


  const onNoteOn = useCallback((noteName: string, gameAreaRect?: DOMRect) => {
    setActiveKeys(prev => new Set(prev).add(noteName));
    setFlashingNotes(prev => [...prev, { id: Date.now() + Math.random(), name: noteName }]);

    if (gameState !== GameState.Playing) return;

    const currentNotes = loopStateRef.current.notes;
    const currentHitNotes = loopStateRef.current.hitNotes;
    const currentSpeed = loopStateRef.current.speed;
    
    const now = performance.now();
    const timeToHit = 3000 / currentSpeed;

    // Strict Hit Detection (for Score)
    const notesToHit = currentNotes.filter(note => {
      if (currentHitNotes.has(note.id)) return false;
      const expectedHitTime = note.startTime + timeToHit;
      const timeWindow = 150; // ms
      return note.name.slice(0, -1) === noteName.slice(0, -1) && Math.abs(now - expectedHitTime) < timeWindow;
    });

    if (notesToHit.length > 0) {
      const noteToHit = notesToHit[0];
      const expectedHitTime = noteToHit.startTime + timeToHit;
      const diff = now - expectedHitTime; // Negative = Early, Positive = Late
      
      let label = "Perfect!";
      if (diff < -50) label = "Early";
      else if (diff > 50) label = "Late";

      setHitNotes(prev => new Set(prev).add(noteToHit.id));
      setHitFeedback(prev => new Map(prev).set(noteToHit.id, { diff, label, id: Date.now() }));

      setScore(prev => prev + 10 * loopStateRef.current.multiplier);
      setHitNotesCount(prev => prev + 1);
      setStreak(prev => prev + 1);
      
      // Start tracking duration for this note
      activeHitNotesRef.current.set(noteName, { 
          startTime: now, 
          targetDuration: noteToHit.duration,
          id: noteToHit.id 
      });

      if (gameAreaRect) {
          const noteElement = document.getElementById(`note-${noteToHit.id}`);
          if (noteElement) {
            const noteRect = noteElement.getBoundingClientRect();
             setSparklePosition({
              x: noteRect.left - gameAreaRect.left + noteRect.width / 2,
              y: noteRect.top - gameAreaRect.top + noteRect.height / 2,
            });
          }
      }
    } else {
        // Loose Hit Detection (for Benchmark Feedback only)
        const looseNotes = currentNotes.filter(note => {
            if (currentHitNotes.has(note.id)) return false;
            const expectedHitTime = note.startTime + timeToHit;
            return note.name.slice(0, -1) === noteName.slice(0, -1) && Math.abs(now - expectedHitTime) < 1000;
        });

        if (looseNotes.length > 0) {
            const nearestNote = looseNotes.sort((a,b) => Math.abs(now - (a.startTime + timeToHit)) - Math.abs(now - (b.startTime + timeToHit)))[0];
            const expectedHitTime = nearestNote.startTime + timeToHit;
            const diff = now - expectedHitTime;
            
            setHitFeedback(prev => {
                if (!prev.has(nearestNote.id)) {
                    return new Map(prev).set(nearestNote.id, { diff, label: diff < 0 ? "Too Early" : "Too Late", id: Date.now() });
                }
                return prev;
            });
        }
        
        setStreak(0);
    }
  }, [gameState]);

  const onNoteOff = useCallback((noteName: string) => {
     setActiveKeys(prev => {
        const newSet = new Set(prev);
        newSet.delete(noteName);
        return newSet;
      });
      
      // Calculate duration accuracy
      const hitData = activeHitNotesRef.current.get(noteName);
      if (hitData) {
          const duration = performance.now() - hitData.startTime;
          const target = hitData.targetDuration * 1000;
          // Calculate percentage difference. 1.0 is perfect.
          // e.g., target 1000, actual 800 -> diff 200 -> 0.2 error -> 0.8 score.
          // e.g., target 1000, actual 1500 -> diff 500 -> 0.5 error -> 0.5 score.
          let accuracy = 1 - Math.abs(duration - target) / target;
          accuracy = Math.max(0, Math.min(1, accuracy)); // Clamp 0-1
          
          durationScoresRef.current.push(accuracy);
          activeHitNotesRef.current.delete(noteName);
      }
  }, []);

  return {
      gameState,
      score,
      multiplier,
      streak,
      hitNotesCount,
      notes,
      activeKeys,
      autopilotKeys,
      hitNotes,
      missedNotes,
      hitFeedback,
      flashingNotes,
      setFlashingNotes,
      sparklePosition,
      setSparklePosition,
      elapsedTime,
      handleStart,
      handleStop,
      onNoteOn,
      onNoteOff
  };
};
