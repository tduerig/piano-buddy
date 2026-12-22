
import React, { useState, useEffect, useCallback, useRef, useMemo } from 'react';
import { PianoKeyboard } from './components/PianoKeyboard';
import { GameArea } from './components/GameArea';
import { GameControls } from './components/GameControls';
import { ScoreDisplay } from './components/ScoreDisplay';
import { DetectionAlgorithm, LeaderboardEntry, GameState } from './types';
import { useNoteDetection } from './hooks/useNoteDetection';
import { useSynth } from './hooks/useSynth';
import { useSongs } from './hooks/useSongs';
import { useGameEngine } from './hooks/useGameEngine';
import { Sparkles } from './components/Sparkles';
import { UploadSheetMusic } from './components/UploadSheetMusic';
import { SheetMusic } from './components/SheetMusic';
import { CalibrationGuide } from './components/CalibrationGuide';
import { NoteSignalVisualizer } from './components/NoteSignalVisualizer';
import { Spectrogram } from './components/Spectrogram';
import { SongGenerator } from './components/SongGenerator';
import { DetectionFlash } from './components/DetectionFlash';
import { Leaderboard } from './components/Leaderboard';
import { HelpModal } from './components/HelpModal';

type RawDetection = { note: string; time: number; score: number };
type DetectionSettings = {
  [key in DetectionAlgorithm]: {
    threshold: number;
    delay: number;
    isCalibrated: boolean;
  }
}

const ErrorModal: React.FC<{ error: string }> = ({ error }) => {
  const handleRefresh = () => {
    window.location.reload();
  };

  return (
    <div className="fixed inset-0 bg-black bg-opacity-80 flex items-center justify-center z-50 p-4" role="alertdialog" aria-modal="true" aria-labelledby="error-title" aria-describedby="error-description">
      <div className="bg-gray-800 p-8 rounded-lg shadow-2xl text-center flex flex-col items-center max-w-lg w-full relative">
        <h2 id="error-title" className="text-3xl font-bold text-red-400 mb-4">Microphone Error</h2>
        <div id="error-description">
            <p className="text-gray-300 mb-6">{error}</p>
            <button
              onClick={handleRefresh}
              className="bg-purple-600 hover:bg-purple-700 text-white font-bold py-2 px-6 rounded-md transition duration-300 ease-in-out"
            >
              Refresh Page
            </button>
        </div>
      </div>
    </div>
  );
};

const App: React.FC = () => {
  // --- Audio / Synth Hooks ---
  const { startTone, stopTone, setNoiseLevel, initContext: initSynth, instrument, setInstrument, loopbackStream, setSilentNode } = useSynth();
  
  // --- Song Management Hook ---
  const { songs, activeSong, handleSongChange, handleFileUpload, handleGenerateSong, isTranscribing, transcriptionError, isGenerating, generationError } = useSongs();
  
  // --- Game Engine Hook ---
  const [speed, setSpeed] = useState(1);
  const [isAutopilot, setIsAutopilot] = useState(false);
  const [leaderboard, setLeaderboard] = useState<LeaderboardEntry[]>([]);
  const [isLeaderboardOpen, setIsLeaderboardOpen] = useState(false);
  const [isHelpOpen, setIsHelpOpen] = useState(false);
  
  // Benchmark State
  const [isBenchmarking, setIsBenchmarking] = useState(false);
  const [lastBenchmarkResult, setLastBenchmarkResult] = useState<LeaderboardEntry | null>(null);

  useEffect(() => {
    const saved = localStorage.getItem('pianoBuddy_leaderboard');
    if (saved) {
        try { setLeaderboard(JSON.parse(saved)); } catch (e) { console.error('Failed to load leaderboard', e); }
    }
  }, []);

  const saveToLeaderboard = useCallback((entry: LeaderboardEntry) => {
      setLeaderboard(prev => {
          const updated = [...prev, entry];
          localStorage.setItem('pianoBuddy_leaderboard', JSON.stringify(updated));
          return updated;
      });
  }, []);
  
  // --- Calibration State (declared before use) ---
  const [isCalibrating, setIsCalibrating] = useState(false);
  const [detectionAlgorithm, setDetectionAlgorithm] = useState<DetectionAlgorithm>('yin');

  const handleSaveGameScore = useCallback((score: number, accuracy: number, durationAccuracy: number) => {
      if (isBenchmarking) {
          const entry: LeaderboardEntry = {
              id: Date.now().toString(),
              songName: activeSong.name,
              score,
              accuracy,
              durationAccuracy,
              playerType: 'AI',
              date: new Date().toISOString(),
              algorithm: detectionAlgorithm
          };
          saveToLeaderboard(entry);
          setLastBenchmarkResult(entry);
          setIsBenchmarking(false);
          setIsAutopilot(false);
          setIsCalibrating(false); // Close calibration if open
          setIsLeaderboardOpen(true); // Open leaderboard to show results immediately
      } else if (score > 0 && !isAutopilot) {
           saveToLeaderboard({
                id: Date.now().toString(),
                songName: activeSong.name,
                score,
                accuracy,
                durationAccuracy,
                playerType: 'Human',
                date: new Date().toISOString()
           });
           setIsLeaderboardOpen(true);
      }
  }, [activeSong, isAutopilot, saveToLeaderboard, isBenchmarking, detectionAlgorithm]);

  const { 
      gameState, score, multiplier, streak, hitNotesCount, notes, activeKeys, autopilotKeys, hitNotes, missedNotes, hitFeedback, flashingNotes, setFlashingNotes, 
      sparklePosition, setSparklePosition, elapsedTime, handleStart, handleStop, onNoteOn, onNoteOff: engineNoteOff 
  } = useGameEngine({ 
      activeSong, 
      speed, 
      isAutopilot, 
      startTone, 
      stopTone,
      onSaveScore: handleSaveGameScore
  });

  // --- Local UI State ---
  const [isLoopback, setIsLoopback] = useState(false); 
  const [isSilent, setIsSilent] = useState(false);
  const [noiseLevel, setNoiseLevelState] = useState(0);
  const [frequencyData, setFrequencyData] = useState<Uint8Array | null>(null);
  const [isSpectrogramVisible, setIsSpectrogramVisible] = useState(true);
  const [micError, setMicError] = useState<string | null>(null);

  // --- Calibration Settings ---
  const [detectionSettings, setDetectionSettings] = useState<DetectionSettings>({
    peakPicking: { threshold: 80, delay: 200, isCalibrated: false },
    hps: { threshold: 80, delay: 200, isCalibrated: false },
    yin: { threshold: 0.85, delay: 200, isCalibrated: true },
  });
  const [noteThreshold, setNoteThreshold] = useState(detectionSettings.hps.threshold);
  const [noteOffDelay, setNoteOffDelay] = useState(detectionSettings.hps.delay);

  const [rawDetectionsForCalib, setRawDetectionsForCalib] = useState<RawDetection[]>([]);
  const [detectionModeForCalib, setDetectionModeForCalib] = useState<'idle' | 'detecting' | 'calibrating_noise' | 'calibrating_signal' | 'calibrating_clarity'>('idle');
  const [calibMetrics, setCalibMetrics] = useState<{noise: number | null, signal: number | null, suggestedClarity: number | null}>({ noise: null, signal: null, suggestedClarity: null });
  const calibrationDataRef = useRef<{ noise: number[], signal: number[] }>({ noise: [], signal: [] });
  const [isRecording, setIsRecording] = useState(false);
  const [recordedSession, setRecordedSession] = useState<RawDetection[]>([]);
  const [recordedFrequencyFrames, setRecordedFrequencyFrames] = useState<Uint8Array[]>([]);
  const [micGain, setMicGain] = useState(1);
  const [currentVolume, setCurrentVolume] = useState(0);

  // --- Refs ---
  const gameAreaRef = useRef<HTMLDivElement>(null);

  // --- Effects & Handlers ---

  useEffect(() => {
    const newSettings = detectionSettings[detectionAlgorithm];
    setNoteThreshold(newSettings.threshold);
    setNoteOffDelay(newSettings.delay);
  }, [detectionAlgorithm, detectionSettings]);

  useEffect(() => {
    if (isAutopilot) setIsLoopback(true);
  }, [isAutopilot]);

  useEffect(() => {
      setSilentNode(isSilent);
  }, [isSilent, setSilentNode]);

  const onRawNoteDetected = useCallback((detection: RawDetection) => {
      if (isCalibrating) {
        setRawDetectionsForCalib(prev => [...prev, detection].slice(-5000));
      }
      if (isRecording) {
        setRecordedSession(prev => [...prev, detection]);
      }
  }, [isCalibrating, isRecording]);
  
  const handleFrequencyData = useCallback((data: Uint8Array) => {
    setFrequencyData(data);
    if (isRecording) {
      if (recordedFrequencyFrames.length < 600) {
        setRecordedFrequencyFrames(prev => [...prev, data]);
      } else {
        setIsRecording(false);
      }
    }
  }, [isRecording, recordedFrequencyFrames.length]);
  
  const detectionMode = useMemo(() => {
    if (detectionModeForCalib !== 'idle') return detectionModeForCalib;
    if (gameState === GameState.Playing || isCalibrating) return 'detecting';
    return 'idle';
  }, [gameState, isCalibrating, detectionModeForCalib]);
  
  const handleCalibrationData = useCallback((data: { type: 'noise' | 'signal', value: number }) => {
    calibrationDataRef.current[data.type].push(data.value);
  }, []);

  // Stabilize the onNoteOn callback for the hook
  const handleNoteOnForHook = useCallback((note: string) => {
      // Pass the bounding rect of the unified game container for sparkle positioning
      onNoteOn(note, gameAreaRef.current?.getBoundingClientRect());
  }, [onNoteOn]);

  useNoteDetection({
    onNoteOn: handleNoteOnForHook,
    onNoteOff: engineNoteOff,
    onFrequencyData: handleFrequencyData,
    isMicPaused: false,
    mode: detectionMode,
    noteThreshold,
    noteOffDelay,
    onCalibrationData: handleCalibrationData,
    onRawNoteDetected,
    onError: (err) => setMicError(err.message),
    algorithm: detectionAlgorithm,
    gain: micGain,
    onVolumeChange: setCurrentVolume,
    inputStream: isLoopback ? loopbackStream : null,
  });

  const saveCalibration = (newSettings: { threshold: number, delay: number }) => {
      setDetectionSettings(prev => ({
          ...prev,
          [detectionAlgorithm]: {
              ...prev[detectionAlgorithm],
              ...newSettings,
              isCalibrated: true
          }
      }));
      setNoteThreshold(newSettings.threshold);
      setNoteOffDelay(newSettings.delay);
      setIsCalibrating(false);
  };

  const handleNoiseLevelChange = (level: number) => {
      setNoiseLevelState(level);
      setNoiseLevel(level);
  };

  const handleStartVisualBenchmark = () => {
      setIsCalibrating(false);
      setIsBenchmarking(true);
      setIsAutopilot(true); // Autopilot generates sound
      setIsLoopback(true);  // Loopback listens to it
      initSynth();
      handleStart();
  };

  // Calibration Helper Functions
  const startCalib = (mode: typeof detectionModeForCalib, type: 'noise' | 'signal', duration: number) => {
      calibrationDataRef.current[type] = [];
      setDetectionModeForCalib(mode);
      setTimeout(() => {
          const values = calibrationDataRef.current[type];
          const avg = values.reduce((a, b) => a + b, 0) / (values.length || 1);
          const max = Math.max(...values, 0);
          setCalibMetrics(prev => ({ 
              ...prev, 
              [type === 'noise' ? 'noise' : (mode === 'calibrating_clarity' ? 'suggestedClarity' : 'signal')]: type === 'noise' ? avg : (mode === 'calibrating_clarity' ? avg : max) 
          }));
          setDetectionModeForCalib('idle');
      }, duration);
  };

  return (
    <div className="flex flex-col h-screen overflow-hidden bg-gray-900 font-sans relative">
      {micError && <ErrorModal error={micError} />}

      {/* Main Game Area */}
      <div className="flex-1 relative z-10 flex flex-col items-center justify-end overflow-hidden pb-4">
        
        {/* Help Button */}
        <button 
             onClick={() => setIsHelpOpen(true)}
             className="absolute top-4 right-84 z-50 text-gray-400 hover:text-white transition-colors bg-gray-800 p-2 rounded-full shadow-lg"
             title="Help & Info"
        >
             <svg xmlns="http://www.w3.org/2000/svg" className="h-6 w-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8.228 9c.549-1.165 2.03-2 3.772-2 2.21 0 4 1.343 4 3 0 1.4-1.278 2.575-3.006 2.907-.542.104-.994.54-.994 1.093m0 3h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
             </svg>
        </button>

        {/* 
            Background Spectrogram 
            Adjusted to fill from bottom (keyboard) upwards into distance.
        */}
        {isSpectrogramVisible && (
            <div 
                className="absolute inset-x-0 bottom-32 top-0 pointer-events-none z-0"
                style={{
                    maskImage: 'linear-gradient(to top, black 50%, transparent 100%)',
                    WebkitMaskImage: 'linear-gradient(to top, black 50%, transparent 100%)'
                }}
            >
                <Spectrogram frequencyData={frequencyData} />
            </div>
        )}

        {/* 
            UNIFIED GAME CONTAINER
            Strict width alignment.
        */}
        <div 
            ref={gameAreaRef} 
            className="relative w-full max-w-5xl h-full flex flex-col justify-end"
        >
             {/* Falling Notes Area */}
             <div className="absolute inset-0 pointer-events-none z-20 overflow-hidden">
                 <GameArea notes={notes} speed={speed} hitNotes={hitNotes} hitFeedback={hitFeedback} />
             </div>

             {/* Keyboard and Visualizers */}
             <div className="w-full px-4 relative z-30">
                 {/* Flashing Indicators */}
                 {flashingNotes.map((note) => (
                    <DetectionFlash key={note.id} noteName={note.name} onComplete={() => setFlashingNotes(prev => prev.filter(n => n.id !== note.id))} />
                 ))}

                 <div className="h-32 w-full relative">
                    {/* Key Signal Visualizer */}
                    <div className="absolute inset-0 opacity-50 pointer-events-none">
                         <NoteSignalVisualizer frequencyData={frequencyData} />
                    </div>
                    <PianoKeyboard 
                        activeKeys={activeKeys}
                        autopilotKeys={autopilotKeys}
                        onPlayNote={(n) => { startTone(n); initSynth(); }}
                        onStopNote={stopTone}
                    />
                 </div>

                 {/* Sparkles Effect */}
                 {sparklePosition && (
                    <div className="absolute top-0 left-0 pointer-events-none z-50">
                       <Sparkles x={sparklePosition.x} y={sparklePosition.y} onComplete={() => setSparklePosition(null)} />
                    </div>
                 )}
             </div>
        </div>
        
        {/* Score & Sheet Music Overlay - Pushed to top */}
        <div className="absolute top-0 left-0 w-full p-4 z-40 pointer-events-none flex flex-col items-center">
             <div className="max-w-5xl w-full">
                 <div className="flex justify-between items-start">
                    <ScoreDisplay score={score} multiplier={multiplier} streak={streak} hitNotesCount={hitNotesCount} />
                 </div>
                 <div className="w-full overflow-hidden flex justify-center mt-2">
                    <SheetMusic song={activeSong} width={Math.min(window.innerWidth, 1024)} elapsedTime={elapsedTime} speed={speed} hitNotes={hitNotes} missedNotes={missedNotes} />
                 </div>
             </div>
        </div>
      </div>

      {/* Sidebar / Controls */}
      <div className="absolute top-20 right-4 w-80 z-40 flex flex-col gap-4 max-h-[85vh] overflow-y-auto pr-2">
         <GameControls
            songs={songs}
            activeSongName={activeSong.name}
            onSongChange={handleSongChange}
            speed={speed}
            onSpeedChange={setSpeed}
            onStart={() => { initSynth(); handleStart(); }}
            onStop={handleStop}
            onStartCalibration={() => { setIsCalibrating(true); setRawDetectionsForCalib([]); }}
            gameState={gameState}
            isCurrentAlgoCalibrated={detectionSettings[detectionAlgorithm].isCalibrated}
            isSpectrogramVisible={isSpectrogramVisible}
            onSpectrogramToggle={setIsSpectrogramVisible}
            detectionAlgorithm={detectionAlgorithm}
            onAlgorithmChange={setDetectionAlgorithm}
            isAutopilot={isAutopilot}
            onAutopilotToggle={setIsAutopilot}
            noiseLevel={noiseLevel}
            onNoiseLevelChange={handleNoiseLevelChange}
            instrument={instrument}
            onInstrumentChange={setInstrument}
            onOpenLeaderboard={() => setIsLeaderboardOpen(true)}
         />
         <SongGenerator onGenerateSong={handleGenerateSong} isGenerating={isGenerating} error={generationError} />
         <UploadSheetMusic onFileUpload={handleFileUpload} isTranscribing={isTranscribing} error={transcriptionError} />
      </div>
      
      {/* Modals */}
      {isHelpOpen && <HelpModal onClose={() => setIsHelpOpen(false)} />}
      
      {isCalibrating && (
          <CalibrationGuide 
              algorithm={detectionAlgorithm}
              initialSettings={{
                  threshold: detectionSettings[detectionAlgorithm].threshold,
                  delay: detectionSettings[detectionAlgorithm].delay
              }}
              onSave={saveCalibration}
              onCancel={() => setIsCalibrating(false)}
              rawDetections={rawDetectionsForCalib}
              onClearDetections={() => setRawDetectionsForCalib([])}
              frequencyData={frequencyData}
              metrics={calibMetrics}
              onStartNoiseMeasure={() => startCalib('calibrating_noise', 'noise', 2000)}
              onStartSignalMeasure={() => startCalib('calibrating_signal', 'signal', 3000)}
              onStartClarityMeasure={() => startCalib('calibrating_clarity', 'signal', 3000)}
              detectionModeForCalib={detectionModeForCalib}
              isRecording={isRecording}
              onStartRecording={() => { setIsRecording(true); setRecordedSession([]); setRecordedFrequencyFrames([]); }}
              onStopRecording={() => setIsRecording(false)}
              recordedSession={recordedSession}
              recordedFrequencyFrames={recordedFrequencyFrames}
              micGain={micGain}
              onMicGainChange={setMicGain}
              currentVolume={currentVolume}
              // Benchmark Props
              onInitAudio={initSynth}
              onPlayTestNote={(n) => { startTone(n); }}
              onStopTestNote={stopTone}
              onSetAlgorithm={setDetectionAlgorithm}
              isSilent={isSilent}
              onSetSilent={setIsSilent}
              onSetLoopback={setIsLoopback}
              isLoopback={isLoopback}
              activeSong={activeSong}
              onSaveBenchmarkScore={saveToLeaderboard}
              onStartVisualBenchmark={handleStartVisualBenchmark}
              lastBenchmarkResult={lastBenchmarkResult}
          />
      )}

      <Leaderboard 
         entries={leaderboard} 
         isOpen={isLeaderboardOpen} 
         onClose={() => setIsLeaderboardOpen(false)}
         activeSongName={activeSong.name}
      />
    </div>
  );
};

export default App;
