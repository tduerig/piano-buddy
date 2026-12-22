
import React, { useState } from 'react';
import { Song, GameState, DetectionAlgorithm, InstrumentType } from '../types';

interface GameControlsProps {
  songs: Song[];
  activeSongName: string;
  onSongChange: (songName: string) => void;
  speed: number;
  onSpeedChange: (speed: number) => void;
  onStart: () => void;
  onStop: () => void;
  onStartCalibration: () => void;
  gameState: GameState;
  isCurrentAlgoCalibrated: boolean;
  isSpectrogramVisible: boolean;
  onSpectrogramToggle: (isVisible: boolean) => void;
  detectionAlgorithm: DetectionAlgorithm;
  onAlgorithmChange: (algorithm: DetectionAlgorithm) => void;
  isAutopilot: boolean;
  onAutopilotToggle: (active: boolean) => void;
  noiseLevel: number;
  onNoiseLevelChange: (level: number) => void;
  instrument: InstrumentType;
  onInstrumentChange: (inst: InstrumentType) => void;
  onOpenLeaderboard: () => void;
}

export const GameControls: React.FC<GameControlsProps> = ({
  songs, activeSongName, onSongChange, speed, onSpeedChange, onStart, onStop, onStartCalibration, gameState, isCurrentAlgoCalibrated, isSpectrogramVisible, onSpectrogramToggle, detectionAlgorithm, onAlgorithmChange,
  isAutopilot, onAutopilotToggle, noiseLevel, onNoiseLevelChange, instrument, onInstrumentChange, onOpenLeaderboard
}) => {
  const [showInputSettings, setShowInputSettings] = useState(false);
  
  const startButtonTooltip = !isCurrentAlgoCalibrated 
    ? `For best results, calibrate the microphone for the '${detectionAlgorithm}' mode first.`
    : "Start the game";

  return (
    <div className="bg-gray-800 p-4 rounded-lg shadow-lg flex flex-col gap-4">
      <h2 className="text-xl font-bold text-purple-300 border-b border-gray-700 pb-2 flex justify-between items-center">
          Controls
          <button 
            onClick={onOpenLeaderboard}
            className="text-xs bg-gray-700 hover:bg-gray-600 text-purple-300 px-2 py-1 rounded transition-colors"
          >
            🏆 Leaderboard
          </button>
      </h2>
      
      <div>
        <label className="block text-sm font-medium text-gray-300 mb-1">Instrument</label>
        <select
          value={instrument}
          onChange={(e) => onInstrumentChange(e.target.value as InstrumentType)}
          className="w-full bg-gray-700 border border-gray-600 rounded-md p-2 text-white focus:ring-purple-500 focus:border-purple-500"
        >
          <option value="piano">Grand Piano</option>
          <option value="whistle">Whistling</option>
          <option value="trumpet">Trumpet</option>
          <option value="synth-pop">Synth Pop (80s)</option>
          <option value="synth-electro">Electro Saw</option>
        </select>
      </div>

      <div>
        <label className="block text-sm font-medium text-gray-300 mb-1">Detection Mode</label>
        <div className="flex bg-gray-700 rounded-md p-1">
          <button
            onClick={() => onAlgorithmChange('peakPicking')}
            disabled={gameState === GameState.Playing}
            className={`flex-1 p-1 text-sm rounded-md transition-colors ${detectionAlgorithm === 'peakPicking' ? 'bg-purple-600 text-white' : 'text-gray-300 hover:bg-gray-600'} disabled:cursor-not-allowed disabled:text-gray-500`}
            aria-pressed={detectionAlgorithm === 'peakPicking'}
            title="Fast but less accurate. Good for clear signals."
          >
            Fast
          </button>
          <button
            onClick={() => onAlgorithmChange('hps')}
            disabled={gameState === GameState.Playing}
            className={`flex-1 p-1 text-sm rounded-md transition-colors ${detectionAlgorithm === 'hps' ? 'bg-purple-600 text-white' : 'text-gray-300 hover:bg-gray-600'} disabled:cursor-not-allowed disabled:text-gray-500`}
            aria-pressed={detectionAlgorithm === 'hps'}
            title="More accurate, better at filtering overtones. Recommended."
          >
            Accurate
          </button>
          <button
            onClick={() => onAlgorithmChange('yin')}
            disabled={gameState === GameState.Playing}
            className={`flex-1 p-1 text-sm rounded-md transition-colors ${detectionAlgorithm === 'yin' ? 'bg-purple-600 text-white' : 'text-gray-300 hover:bg-gray-600'} disabled:cursor-not-allowed disabled:text-gray-500`}
            aria-pressed={detectionAlgorithm === 'yin'}
            title="Best for single-note instruments like vocals."
          >
            Vocal
          </button>
        </div>
      </div>
      
      <div>
        <label htmlFor="song-select" className="block text-sm font-medium text-gray-300 mb-1">Song</label>
        <select
          id="song-select"
          value={activeSongName}
          onChange={(e) => onSongChange(e.target.value)}
          className="w-full bg-gray-700 border border-gray-600 rounded-md p-2 text-white focus:ring-purple-500 focus:border-purple-500"
          disabled={gameState === GameState.Playing}
        >
          {songs.map(song => <option key={song.name} value={song.name}>{song.name}</option>)}
        </select>
      </div>

      <div>
        <label htmlFor="speed-slider" className="block text-sm font-medium text-gray-300 mb-1">Speed: {speed.toFixed(1)}x</label>
        <input
          id="speed-slider"
          type="range"
          min="0.5"
          max="2.0"
          step="0.1"
          value={speed}
          onChange={(e) => onSpeedChange(parseFloat(e.target.value))}
          className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer accent-purple-500"
          disabled={gameState === GameState.Playing}
        />
      </div>

       <div className="flex items-center justify-between mt-2">
            <label htmlFor="spectrogram-toggle" className="text-sm font-medium text-gray-300 cursor-pointer">Rolling Spectrogram</label>
            <div className="relative">
                <input 
                    type="checkbox" 
                    id="spectrogram-toggle" 
                    className="sr-only" 
                    checked={isSpectrogramVisible} 
                    onChange={(e) => onSpectrogramToggle(e.target.checked)}
                />
                <div className={`block w-10 h-6 rounded-full transition-colors ${isSpectrogramVisible ? 'bg-purple-600' : 'bg-gray-600'}`}></div>
                <div className={`dot absolute left-1 top-1 bg-white w-4 h-4 rounded-full transition-transform ${isSpectrogramVisible ? 'transform translate-x-4' : ''}`}></div>
            </div>
       </div>

      {/* Input Settings Collapsible */}
      <div className="border-t border-gray-700 pt-2 mt-2">
          <button 
            onClick={() => setShowInputSettings(!showInputSettings)}
            className="flex items-center justify-between w-full text-left text-sm font-semibold text-gray-400 hover:text-white mb-2"
          >
             Input & Simulation Settings
             <span>{showInputSettings ? '▲' : '▼'}</span>
          </button>
          
          {showInputSettings && (
             <div className="bg-gray-900 bg-opacity-50 p-3 rounded-md space-y-3 animate-fade-in-down">
                 <div className="flex items-center justify-between">
                    <label htmlFor="autopilot-toggle" className="text-sm font-medium text-gray-300 cursor-pointer" title="The app plays notes automatically.">
                        Autopilot (Loopback Test)
                    </label>
                    <div className="relative">
                        <input 
                            type="checkbox" 
                            id="autopilot-toggle" 
                            className="sr-only" 
                            checked={isAutopilot} 
                            onChange={(e) => onAutopilotToggle(e.target.checked)}
                        />
                        <div className={`block w-10 h-6 rounded-full transition-colors ${isAutopilot ? 'bg-blue-600' : 'bg-gray-600'}`}></div>
                        <div className={`dot absolute left-1 top-1 bg-white w-4 h-4 rounded-full transition-transform ${isAutopilot ? 'transform translate-x-4' : ''}`}></div>
                    </div>
                 </div>
                 
                 <div>
                    <label htmlFor="noise-slider" className="block text-sm font-medium text-gray-300 mb-1">Simulated Noise (Pink): {(noiseLevel * 100).toFixed(0)}%</label>
                    <input
                        id="noise-slider"
                        type="range"
                        min="0"
                        max="0.5"
                        step="0.01"
                        value={noiseLevel}
                        onChange={(e) => onNoiseLevelChange(parseFloat(e.target.value))}
                        className="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer accent-red-500"
                    />
                 </div>
             </div>
          )}
      </div>
      
      <button
          onClick={onStartCalibration}
          disabled={gameState === GameState.Playing}
          className="w-full text-sm bg-blue-600 hover:bg-blue-700 text-white font-bold py-2 px-4 rounded-md transition duration-300 ease-in-out disabled:bg-gray-600 disabled:cursor-not-allowed mt-2"
      >
          Calibrate & Benchmark
      </button>

      <div className="flex flex-col gap-2 mt-2">
        {gameState !== GameState.Playing ? (
          <div className="relative" title={startButtonTooltip}>
            <button
              onClick={onStart}
              className="w-full bg-green-500 hover:bg-green-600 text-white font-bold py-2 px-4 rounded-md transition duration-300 ease-in-out transform hover:scale-105 disabled:bg-gray-600 disabled:cursor-not-allowed disabled:transform-none"
            >
              Start
            </button>
           </div>
        ) : (
          <button
            onClick={onStop}
            className="w-full bg-red-500 hover:bg-red-600 text-white font-bold py-2 px-4 rounded-md transition duration-300 ease-in-out transform hover:scale-105"
          >
            Stop
          </button>
        )}
      </div>
    </div>
  );
};
