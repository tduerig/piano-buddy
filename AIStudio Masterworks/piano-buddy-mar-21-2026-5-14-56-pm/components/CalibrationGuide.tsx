
import React, { useState, useEffect, useMemo, useRef } from 'react';
import { FrequencyHeatmap } from './FrequencyHeatmap';
import { DetectionAlgorithm, Song, LeaderboardEntry } from '../types';
import { RecordedSpectrogram } from './RecordedSpectrogram';
import { PianoKeyboard } from './PianoKeyboard';

type RawDetection = { note: string; time: number; score: number };

interface CalibrationGuideProps {
  algorithm: DetectionAlgorithm;
  initialSettings: { threshold: number, delay: number };
  onSave: (newSettings: { threshold: number, delay: number }) => void;
  onCancel: () => void;
  rawDetections: RawDetection[];
  onClearDetections: () => void;
  frequencyData: Uint8Array | null;
  metrics: { noise: number | null, signal: number | null, suggestedClarity: number | null };
  onStartNoiseMeasure: () => void;
  onStartSignalMeasure: () => void;
  onStartClarityMeasure: () => void;
  detectionModeForCalib: 'idle' | 'detecting' | 'calibrating_noise' | 'calibrating_signal' | 'calibrating_clarity';
  isRecording: boolean;
  onStartRecording: () => void;
  onStopRecording: () => void;
  recordedSession: RawDetection[];
  recordedFrequencyFrames: Uint8Array[];
  micGain: number;
  onMicGainChange: (gain: number) => void;
  currentVolume: number;
  // Loopback / Benchmark props
  onPlayTestNote: (note: string) => void;
  onStopTestNote: (note: string) => void;
  onSetAlgorithm: (algo: DetectionAlgorithm) => void;
  isSilent: boolean;
  onSetSilent: (silent: boolean) => void;
  onSetLoopback: (enabled: boolean) => void;
  isLoopback: boolean;
  activeSong: Song;
  onSaveBenchmarkScore: (entry: LeaderboardEntry) => void;
  onStartVisualBenchmark: () => void;
  lastBenchmarkResult: LeaderboardEntry | null;
}

const getFilteredDetections = (rawDetections: RawDetection[], delay: number, threshold: number) => {
    if (rawDetections.length < 1) return { filteredDetections: [], startTime: 0, duration: 1 };
    
    const sortedDetections = [...rawDetections].sort((a, b) => a.time - b.time);
    const amplitudeFiltered = sortedDetections.filter(d => d.score >= threshold);

    if (amplitudeFiltered.length === 0) {
        const firstTime = rawDetections.length > 0 ? rawDetections[0].time : 0;
        const lastTime = rawDetections.length > 0 ? rawDetections[rawDetections.length - 1].time : 0;
        return { filteredDetections: [], startTime: firstTime, duration: Math.max(1, lastTime - firstTime) };
    }

    const onsetDetections: RawDetection[] = [];
    const activeNotes = new Map<string, number>(); // note -> lastSeenTime

    for (const detection of amplitudeFiltered) {
        for (const [note, lastSeen] of activeNotes.entries()) {
            if (detection.time - lastSeen > delay) {
                activeNotes.delete(note);
            }
        }
        if (!activeNotes.has(detection.note)) {
            onsetDetections.push(detection);
        }
        activeNotes.set(detection.note, detection.time);
    }
    const firstTime = rawDetections[0].time;
    const lastTime = rawDetections[rawDetections.length - 1].time;
    return { filteredDetections: onsetDetections, startTime: firstTime, duration: Math.max(1, lastTime - firstTime) };
};

const DetectionVisualizer: React.FC<{
  rawDetections: RawDetection[];
  filteredDetectionsResult: { filteredDetections: RawDetection[], startTime: number, duration: number };
}> = ({ rawDetections, filteredDetectionsResult }) => {

  const { filteredDetections, startTime, duration } = filteredDetectionsResult;

  return (
    <div className="space-y-4">
        <div>
            <div className="flex justify-between items-baseline mb-1">
                <p className="text-sm font-medium text-gray-300">Raw Detections</p>
                <p className="text-sm text-gray-400">Count: <span className="font-bold text-white tabular-nums">{rawDetections.length}</span></p>
            </div>
            <div className="relative h-12 bg-gray-900 rounded-md overflow-hidden border border-gray-700">
                {rawDetections.map((d, i) => (
                    <div
                        key={i}
                        className="absolute top-0 bottom-0 w-px bg-yellow-400 opacity-50"
                        style={{ left: `${((d.time - startTime) / duration) * 100}%` }}
                    />
                ))}
            </div>
        </div>

        <div>
            <div className="flex justify-between items-baseline mb-1">
                <p className="text-sm font-medium text-gray-300">Filtered Notes (What the game sees)</p>
                <p className="text-sm text-gray-400">Count: <span className="font-bold text-white tabular-nums">{filteredDetections.length}</span></p>
            </div>
            <div className="relative h-12 bg-gray-900 rounded-md overflow-hidden border border-gray-700">
                {filteredDetections.map((d, i) => (
                    <div
                        key={i}
                        className="absolute top-0 bottom-0 w-1 bg-green-500"
                        style={{ left: `${((d.time - startTime) / duration) * 100}%` }}
                    >
                         <span className="absolute -top-4 left-0 text-[10px] text-white font-mono bg-gray-800 px-1 rounded">{d.note}</span>
                    </div>
                ))}
            </div>
        </div>
    </div>
  );
};

// --- Benchmark Tab ---
const BenchmarkTab: React.FC<CalibrationGuideProps> = (props) => {
    const { 
        isLoopback, onSetLoopback, isSilent, onSetSilent, 
        algorithm, onSetAlgorithm,
        activeSong, onStartVisualBenchmark, lastBenchmarkResult
    } = props;

    return (
        <div className="flex flex-col h-full overflow-y-auto pr-2">
            <div className="mb-4 bg-gray-700 p-4 rounded-lg flex items-center justify-between">
                <div>
                    <h3 className="text-lg font-bold text-white">Active Song Simulation</h3>
                    <p className="text-gray-400 text-sm">Testing: <span className="text-purple-300 font-bold">{activeSong.name}</span> ({activeSong.notes.length} notes)</p>
                </div>
                <div className="text-right">
                    <p className="text-xs text-gray-400">Settings</p>
                    <div className="flex items-center gap-4 mt-1">
                        <label className="flex items-center space-x-2 cursor-pointer">
                            <input type="checkbox" checked={isLoopback} onChange={e => onSetLoopback(e.target.checked)} className="rounded text-purple-600 focus:ring-purple-500" />
                            <span className="text-xs text-gray-300">Loopback</span>
                        </label>
                        <label className="flex items-center space-x-2 cursor-pointer">
                            <input type="checkbox" checked={isSilent} onChange={e => onSetSilent(e.target.checked)} className="rounded text-purple-600 focus:ring-purple-500" />
                            <span className="text-xs text-gray-300">Silent</span>
                        </label>
                    </div>
                </div>
            </div>

            <div className="mb-6 bg-gray-900 rounded-lg p-6 border border-gray-600 flex flex-col items-center justify-center text-center">
                 <p className="text-gray-300 mb-4 max-w-md">
                    This will close the calibration menu and play the current song in "Autopilot" mode while listening via Loopback.
                    <br/><br/>
                    Watch the main game interface. If detection is working, you will see <span className="text-green-400 font-bold">Perfect</span>, <span className="text-yellow-400 font-bold">Early</span>, or <span className="text-red-400 font-bold">Late</span> indicators on the falling notes.
                 </p>
                 
                 <div className="flex space-x-2 mb-4 w-full max-w-md">
                    {(['peakPicking', 'hps', 'yin'] as DetectionAlgorithm[]).map(algo => (
                         <button
                            key={algo}
                            onClick={() => onSetAlgorithm(algo)}
                            className={`flex-1 py-2 px-3 rounded text-sm font-medium transition-colors ${algorithm === algo ? 'bg-purple-600 text-white shadow-lg scale-105' : 'bg-gray-700 text-gray-300 hover:bg-gray-600'}`}
                        >
                            {algo === 'peakPicking' ? 'Peak' : algo === 'hps' ? 'HPS' : 'YIN'}
                        </button>
                    ))}
                </div>

                 <button
                    onClick={onStartVisualBenchmark}
                    className="bg-blue-600 hover:bg-blue-700 text-white font-bold py-3 px-8 rounded-full shadow-lg transition-transform hover:scale-105 flex items-center gap-2"
                >
                    <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5" viewBox="0 0 20 20" fill="currentColor">
                        <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM9.555 7.168A1 1 0 008 8v4a1 1 0 001.555.832l3-2a1 1 0 000-1.664l-3-2z" clipRule="evenodd" />
                    </svg>
                    Start Visual Benchmark
                </button>
            </div>

            {lastBenchmarkResult && (
                 <div className="bg-gray-800 p-6 rounded-lg border border-gray-600 text-center animate-fade-in mt-auto">
                    <h4 className="text-white font-bold mb-4 border-b border-gray-700 pb-2">Last Run Results</h4>
                    <div className="grid grid-cols-2 gap-6">
                        <div className="bg-gray-900 p-4 rounded-lg">
                            <p className="text-gray-400 text-xs uppercase tracking-widest">Accuracy</p>
                            <div className="text-4xl font-bold text-white my-2">{lastBenchmarkResult.accuracy}%</div>
                            <p className="text-xs text-gray-500">Hit Rate</p>
                        </div>
                        <div className="bg-gray-900 p-4 rounded-lg">
                            <p className="text-gray-400 text-xs uppercase tracking-widest">Duration Match</p>
                            <div className="text-4xl font-bold text-white my-2">{lastBenchmarkResult.durationAccuracy}%</div>
                            <p className="text-xs text-gray-500">Hold Consistency</p>
                        </div>
                    </div>
                    <p className="text-xs text-gray-500 mt-4">Algorithm used: <span className="text-blue-400">{lastBenchmarkResult.algorithm}</span></p>
                 </div>
            )}
        </div>
    );
};

// --- Main Calibration Tab ---
const CalibrationTab: React.FC<CalibrationGuideProps> = (props) => {
    const { 
        algorithm, initialSettings, onSave,
        rawDetections, onClearDetections,
        metrics, onStartNoiseMeasure, onStartSignalMeasure, onStartClarityMeasure, detectionModeForCalib,
        micGain, onMicGainChange, currentVolume
    } = props;

    const [threshold, setThreshold] = useState(initialSettings.threshold);
    const [delay, setDelay] = useState(initialSettings.delay);

    // Apply filtering to visualize the effect of settings
    const filteredResult = useMemo(() => 
        getFilteredDetections(rawDetections, delay, threshold), 
    [rawDetections, delay, threshold]);

    return (
        <div className="flex flex-col h-full overflow-y-auto pr-2">
            <div className="mb-6 space-y-4">
                <div className="p-4 bg-gray-700 rounded-lg">
                    <div className="flex justify-between items-center mb-2">
                        <h4 className="font-semibold text-white">1. Input Gain</h4>
                        <span className="text-xs bg-gray-600 px-2 py-1 rounded text-white">Current: {(currentVolume * 100).toFixed(0)}%</span>
                    </div>
                    <p className="text-sm text-gray-300 mb-2">Adjust microphone sensitivity. Aim for the bar to be green when playing, not red.</p>
                    <input 
                        type="range" min="0" max="5" step="0.1" value={micGain} 
                        onChange={(e) => onMicGainChange(parseFloat(e.target.value))}
                        className="w-full accent-purple-500 h-2 bg-gray-800 rounded-lg appearance-none cursor-pointer"
                    />
                    <div className="w-full bg-gray-800 h-3 rounded-full mt-2 overflow-hidden relative">
                         <div 
                            className={`h-full transition-all duration-100 ${currentVolume > 0.9 ? 'bg-red-500' : currentVolume > 0.1 ? 'bg-green-500' : 'bg-gray-600'}`} 
                            style={{width: `${Math.min(currentVolume * 100, 100)}%`}} 
                        />
                    </div>
                </div>

                <div className="p-4 bg-gray-700 rounded-lg">
                    <h4 className="font-semibold text-white mb-2">2. Auto-Calibrate Threshold</h4>
                    <p className="text-sm text-gray-300 mb-3">
                        {algorithm === 'yin' 
                         ? "Play a note to determine the clarity confidence." 
                         : "First measure silence, then play a note to find the signal strength."}
                    </p>
                    
                    <div className="flex gap-2">
                         {algorithm !== 'yin' && (
                             <button
                                onClick={onStartNoiseMeasure}
                                disabled={detectionModeForCalib !== 'idle'}
                                className="flex-1 bg-gray-600 hover:bg-gray-500 text-white text-sm py-2 rounded transition-colors disabled:opacity-50"
                            >
                                {detectionModeForCalib === 'calibrating_noise' ? 'Measuring...' : 'Measure Noise'}
                            </button>
                         )}
                         <button
                            onClick={algorithm === 'yin' ? onStartClarityMeasure : onStartSignalMeasure}
                            disabled={detectionModeForCalib !== 'idle'}
                            className="flex-1 bg-purple-600 hover:bg-purple-500 text-white text-sm py-2 rounded transition-colors disabled:opacity-50"
                        >
                            {detectionModeForCalib === 'calibrating_signal' || detectionModeForCalib === 'calibrating_clarity' 
                                ? 'Listening...' 
                                : algorithm === 'yin' ? 'Measure Clarity' : 'Measure Signal'}
                        </button>
                    </div>

                    <div className="grid grid-cols-2 gap-4 mt-3 text-sm">
                        {algorithm !== 'yin' && (
                            <div className="bg-gray-800 p-2 rounded">
                                <span className="text-gray-400 block">Noise Floor</span>
                                <span className="text-white font-mono">{metrics.noise ? Math.round(metrics.noise) : '--'}</span>
                            </div>
                        )}
                        <div className="bg-gray-800 p-2 rounded">
                            <span className="text-gray-400 block">{algorithm === 'yin' ? 'Clarity' : 'Signal Max'}</span>
                            <span className="text-white font-mono">
                                {algorithm === 'yin' 
                                 ? (metrics.suggestedClarity ? metrics.suggestedClarity.toFixed(2) : '--') 
                                 : (metrics.signal ? Math.round(metrics.signal) : '--')}
                            </span>
                        </div>
                    </div>
                </div>

                <div className="p-4 bg-gray-700 rounded-lg">
                     <h4 className="font-semibold text-white mb-2">3. Manual Fine-Tuning</h4>
                     <label className="block text-sm text-gray-300 mb-1">
                        Detection Threshold: <span className="text-white font-bold">{algorithm === 'yin' ? threshold.toFixed(2) : Math.round(threshold)}</span>
                     </label>
                     <input
                        type="range"
                        min={algorithm === 'yin' ? 0.01 : 1}
                        max={algorithm === 'yin' ? 0.99 : (algorithm === 'peakPicking' ? 500 : 50000)}
                        step={algorithm === 'yin' ? 0.01 : 10}
                        value={threshold}
                        onChange={(e) => setThreshold(parseFloat(e.target.value))}
                        className="w-full accent-blue-500 h-2 bg-gray-800 rounded-lg appearance-none cursor-pointer mb-4"
                     />
                     
                     <label className="block text-sm text-gray-300 mb-1">
                        Note Off Delay (ms): <span className="text-white font-bold">{delay}ms</span>
                     </label>
                     <input
                        type="range"
                        min="50"
                        max="1000"
                        step="50"
                        value={delay}
                        onChange={(e) => setDelay(parseInt(e.target.value))}
                        className="w-full accent-blue-500 h-2 bg-gray-800 rounded-lg appearance-none cursor-pointer"
                     />
                </div>
            </div>

            <div className="mb-6">
                 <div className="flex justify-between items-center mb-2">
                     <h4 className="font-semibold text-white">Visual Verification</h4>
                     <button onClick={onClearDetections} className="text-xs text-gray-400 hover:text-white underline">Clear</button>
                 </div>
                 <DetectionVisualizer rawDetections={rawDetections} filteredDetectionsResult={filteredResult} />
            </div>

            <div className="mt-auto pt-4 border-t border-gray-700 flex justify-end gap-3">
                 <button onClick={onSave.bind(null, { threshold, delay })} className="bg-green-600 hover:bg-green-700 text-white font-bold py-2 px-6 rounded transition-colors">
                     Save & Apply
                 </button>
            </div>
        </div>
    );
};

export const CalibrationGuide: React.FC<CalibrationGuideProps> = (props) => {
    const { onCancel, frequencyData, isRecording, recordedSession, recordedFrequencyFrames } = props;
    const [activeTab, setActiveTab] = useState<'calibrate' | 'benchmark'>('calibrate');

    return (
        <div className="fixed inset-0 bg-black bg-opacity-90 z-50 flex items-center justify-center p-4 backdrop-blur-sm">
            <div className="bg-gray-800 rounded-xl shadow-2xl w-full max-w-4xl max-h-[90vh] flex flex-col overflow-hidden border border-gray-700">
                {/* Header */}
                <div className="flex items-center justify-between p-4 border-b border-gray-700 bg-gray-800">
                    <h2 className="text-xl font-bold text-white flex items-center">
                        <span className="w-2 h-6 bg-purple-500 mr-3 rounded-full"></span>
                        Microphone Calibration
                    </h2>
                    <div className="flex space-x-2">
                        <button 
                            onClick={() => setActiveTab('calibrate')}
                            className={`px-4 py-1.5 rounded-full text-sm font-medium transition-colors ${activeTab === 'calibrate' ? 'bg-purple-600 text-white' : 'text-gray-400 hover:bg-gray-700'}`}
                        >
                            Calibrate
                        </button>
                        <button 
                            onClick={() => setActiveTab('benchmark')}
                            className={`px-4 py-1.5 rounded-full text-sm font-medium transition-colors ${activeTab === 'benchmark' ? 'bg-blue-600 text-white' : 'text-gray-400 hover:bg-gray-700'}`}
                        >
                            Benchmark
                        </button>
                         <button onClick={onCancel} className="ml-4 text-gray-400 hover:text-white text-2xl leading-none">&times;</button>
                    </div>
                </div>
                
                {/* Visualizer (Always Visible) */}
                <div className="bg-gray-900 p-4 border-b border-gray-700 flex-shrink-0">
                     {isRecording && recordedFrequencyFrames.length > 0 ? (
                         <div className="space-y-2">
                            <p className="text-xs text-gray-400 uppercase tracking-wider font-semibold">Recorded Session</p>
                            <RecordedSpectrogram frequencyFrames={recordedFrequencyFrames} detections={recordedSession} duration={recordedSession.length > 0 ? (recordedSession[recordedSession.length-1].time - recordedSession[0].time) : 1000} />
                         </div>
                     ) : (
                         <>
                            <p className="text-xs text-gray-400 uppercase tracking-wider font-semibold mb-2">Live Signal</p>
                            <FrequencyHeatmap data={frequencyData} isPaused={false} onTogglePause={() => {}} />
                         </>
                     )}
                </div>

                {/* Content Area */}
                <div className="flex-1 overflow-hidden p-6 bg-gray-800">
                    {activeTab === 'calibrate' ? (
                        <CalibrationTab {...props} />
                    ) : (
                        <BenchmarkTab {...props} />
                    )}
                </div>
            </div>
        </div>
    );
};
