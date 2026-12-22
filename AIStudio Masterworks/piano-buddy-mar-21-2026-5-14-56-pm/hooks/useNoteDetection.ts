
import { useEffect, useRef, useCallback } from 'react';
import { NOTE_TO_FREQ } from '../constants';
import { DetectionAlgorithm } from '../types';
import { yin } from './useYin';

type DetectionMode = 'idle' | 'calibrating_noise' | 'calibrating_signal' | 'detecting' | 'calibrating_clarity';

interface UseNoteDetectionProps {
  onNoteOn: (noteName: string) => void;
  onNoteOff: (noteName: string) => void;
  onFrequencyData?: (data: Uint8Array) => void;
  isMicPaused: boolean;
  mode: DetectionMode;
  noteThreshold: number;
  noteOffDelay: number;
  onCalibrationData: (data: { type: 'noise' | 'signal', value: number }) => void;
  onRawNoteDetected: (data: { note: string; score: number; time: number }) => void;
  onError: (error: Error) => void;
  algorithm: DetectionAlgorithm;
  gain: number;
  onVolumeChange: (volume: number) => void;
  inputStream: MediaStream | null;
}

const SAMPLE_RATE = 44100;
const FFT_SIZE = 4096;
const FREQ_TO_NOTE = Object.fromEntries(Object.entries(NOTE_TO_FREQ).map(([note, freq]) => [freq, note]));
const SORTED_FREQS = Object.keys(FREQ_TO_NOTE).map(Number).sort((a, b) => a - b);

const freqToNote = (freq: number): string => {
  const closestFreq = SORTED_FREQS.reduce((prev, curr) => (
    Math.abs(curr - freq) < Math.abs(prev - freq) ? curr : prev
  ));
  return FREQ_TO_NOTE[closestFreq];
};

export const useNoteDetection = ({
  onNoteOn,
  onNoteOff,
  onFrequencyData,
  isMicPaused,
  mode,
  noteThreshold,
  noteOffDelay,
  onCalibrationData,
  onRawNoteDetected,
  onError,
  algorithm,
  gain,
  onVolumeChange,
  inputStream,
}: UseNoteDetectionProps) => {
  const audioContextRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const gainNodeRef = useRef<GainNode | null>(null);
  const animationFrameRef = useRef<number | null>(null);
  const activeNotesRef = useRef<Map<string, number>>(new Map());

  const isMicPausedRef = useRef(isMicPaused);
  const modeRef = useRef(mode);
  const noteThresholdRef = useRef(noteThreshold);
  const noteOffDelayRef = useRef(noteOffDelay);
  const algorithmRef = useRef(algorithm);

  // 1. Stable Refs for Callbacks to prevent re-running setup logic
  const onNoteOnRef = useRef(onNoteOn);
  const onNoteOffRef = useRef(onNoteOff);
  const onFrequencyDataRef = useRef(onFrequencyData);
  const onCalibrationDataRef = useRef(onCalibrationData);
  const onRawNoteDetectedRef = useRef(onRawNoteDetected);
  const onVolumeChangeRef = useRef(onVolumeChange);
  const onErrorRef = useRef(onError);

  // 2. Keep refs synced with props on every render
  useEffect(() => {
    isMicPausedRef.current = isMicPaused;
    modeRef.current = mode;
    noteThresholdRef.current = noteThreshold;
    noteOffDelayRef.current = noteOffDelay;
    algorithmRef.current = algorithm;

    onNoteOnRef.current = onNoteOn;
    onNoteOffRef.current = onNoteOff;
    onFrequencyDataRef.current = onFrequencyData;
    onCalibrationDataRef.current = onCalibrationData;
    onRawNoteDetectedRef.current = onRawNoteDetected;
    onVolumeChangeRef.current = onVolumeChange;
    onErrorRef.current = onError;
  });

  useEffect(() => {
    if (gainNodeRef.current && audioContextRef.current) {
      gainNodeRef.current.gain.setValueAtTime(gain, audioContextRef.current.currentTime);
    }
  }, [gain]);

  // 3. Main Analysis Loop
  const analyseAudio = useCallback(() => {
    if (!analyserRef.current || isMicPausedRef.current) {
      animationFrameRef.current = requestAnimationFrame(analyseAudio);
      return;
    }

    const analyser = analyserRef.current;
    const frequencyData = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteFrequencyData(frequencyData);
    
    const timeDomainData = new Float32Array(analyser.fftSize);
    analyser.getFloatTimeDomainData(timeDomainData);
    
    // Calculate volume
    let sumOfSquares = 0.0;
    for (const amplitude of timeDomainData) {
        sumOfSquares += amplitude * amplitude;
    }
    const rms = Math.sqrt(sumOfSquares / timeDomainData.length);
    if (onVolumeChangeRef.current) onVolumeChangeRef.current(rms * 4);

    if (onFrequencyDataRef.current) {
      onFrequencyDataRef.current(frequencyData);
    }
    
    const currentMode = modeRef.current;
    if (currentMode === 'idle') {
      animationFrameRef.current = requestAnimationFrame(analyseAudio);
      return;
    }

    let detectedNote: string | null = null;
    let noteScore = 0;
    const currentAlgorithm = algorithmRef.current;
    const currentThreshold = noteThresholdRef.current;
    
    // --- Algorithm Logic ---
    if (currentAlgorithm === 'peakPicking') {
        const peaks = [];
        for (let i = 1; i < frequencyData.length - 1; i++) {
            if (frequencyData[i] > frequencyData[i-1] && frequencyData[i] > frequencyData[i+1] && frequencyData[i] > 100) {
                 peaks.push({ freqBin: i, amplitude: frequencyData[i] });
            }
        }

        if (currentMode === 'calibrating_noise') {
            const overallSignal = frequencyData.reduce((sum, val) => sum + val, 0) / frequencyData.length;
            onCalibrationDataRef.current({ type: 'noise', value: overallSignal });
        }

        let bestPeak = { freq: 0, score: 0, note: '' };

        for (const peak of peaks) {
            let score = peak.amplitude;
            const freq = (peak.freqBin * SAMPLE_RATE) / FFT_SIZE;
            
            // Harmonic reinforcement
            for (let j = 2; j <= 4; j++) {
                const harmonicBin = Math.round(peak.freqBin * j);
                if (harmonicBin < frequencyData.length) {
                    score += frequencyData[harmonicBin] / j;
                }
            }
            
            if (score > bestPeak.score) {
                bestPeak = { freq, score, note: freqToNote(freq) };
            }
        }
        
        noteScore = bestPeak.score;
        if (noteScore > currentThreshold) {
            detectedNote = bestPeak.note;
        }

        if (currentMode === 'calibrating_signal' && noteScore > 200) {
            onCalibrationDataRef.current({ type: 'signal', value: noteScore });
        }
        if (currentMode === 'detecting' && noteScore > 0) {
            onRawNoteDetectedRef.current({ note: bestPeak.note, score: noteScore, time: performance.now() });
        }
    } else if (currentAlgorithm === 'hps') {
        const downsamples = 4;
        const processedSpectrum = new Float32Array(frequencyData.length);

        for(let i = 0; i < frequencyData.length; i++) {
            processedSpectrum[i] = frequencyData[i];
        }
        
        for (let d = 2; d <= downsamples; d++) {
            for (let i = 0; i < Math.floor(frequencyData.length / d); i++) {
                processedSpectrum[i] += frequencyData[i * d];
            }
        }

        let maxAmp = 0;
        let maxBin = -1;
        
        const minFreq = NOTE_TO_FREQ['C3'];
        const maxFreq = NOTE_TO_FREQ['C6'];
        const minBin = Math.round(minFreq * FFT_SIZE / SAMPLE_RATE);
        const maxBinSearch = Math.round(maxFreq * FFT_SIZE / SAMPLE_RATE);

        for (let i = minBin; i < maxBinSearch && i < processedSpectrum.length; i++) {
            if (processedSpectrum[i] > maxAmp) {
                maxAmp = processedSpectrum[i];
                maxBin = i;
            }
        }
        
        noteScore = maxAmp;
        if (maxBin > 0) {
            const freq = (maxBin * SAMPLE_RATE) / FFT_SIZE;
            const noteName = freqToNote(freq);
            if (noteScore > currentThreshold) {
                detectedNote = noteName;
            }
            
            if (currentMode === 'calibrating_signal' && noteScore > 100) { 
                onCalibrationDataRef.current({ type: 'signal', value: noteScore });
            }
            if (currentMode === 'detecting' && noteScore > 0) {
                onRawNoteDetectedRef.current({ note: noteName, score: noteScore, time: performance.now() });
            }
        }

         if (currentMode === 'calibrating_noise') {
            const overallSignal = frequencyData.reduce((sum, val) => sum + val, 0) / frequencyData.length;
            onCalibrationDataRef.current({ type: 'noise', value: overallSignal });
        }
    } else { // YIN
        const RMS_THRESHOLD = 0.005;
        if (rms >= RMS_THRESHOLD) {
            const result = yin(timeDomainData, audioContextRef.current!.sampleRate, 0.15);
            if (result) {
                noteScore = result.probability;
                const noteName = freqToNote(result.frequency);
                
                if (currentMode === 'calibrating_clarity' && noteScore > 0) {
                    onCalibrationDataRef.current({ type: 'signal', value: noteScore }); 
                }

                if (currentMode === 'detecting') {
                    onRawNoteDetectedRef.current({ note: noteName, score: noteScore, time: performance.now() });
                }

                if (noteScore > currentThreshold) {
                    detectedNote = noteName;
                }
            }
        }
    }

    const now = performance.now();
    const activeNotes = activeNotesRef.current;
    
    // Check for stopped notes
    for (const [note, lastSeen] of activeNotes.entries()) {
        if (now - lastSeen > noteOffDelayRef.current) {
            onNoteOffRef.current(note);
            activeNotes.delete(note);
        }
    }

    // Check for new or sustained notes
    if (detectedNote) {
        if (!activeNotes.has(detectedNote)) {
            onNoteOnRef.current(detectedNote);
        }
        activeNotes.set(detectedNote, now);
    }
    
    animationFrameRef.current = requestAnimationFrame(analyseAudio);
  }, []); // Stable deps

  // 4. Audio Setup Effect
  useEffect(() => {
    let streamRef: MediaStream | null = null;
    const cleanup = () => {
        if (animationFrameRef.current) {
            cancelAnimationFrame(animationFrameRef.current);
        }
        if (streamRef) {
            if (!inputStream) {
                streamRef.getTracks().forEach(track => track.stop());
            }
        }
        if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
            audioContextRef.current.close().catch(console.error);
        }
    };
    
    const setupAudio = async () => {
        cleanup();
        try {
            let stream: MediaStream;
            
            if (inputStream) {
                stream = inputStream;
            } else {
                stream = await navigator.mediaDevices.getUserMedia({ 
                    audio: {
                        echoCancellation: false,
                        autoGainControl: false,
                        noiseSuppression: false,
                    }
                });
            }
            
            streamRef = stream;
            const context = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: SAMPLE_RATE });
            audioContextRef.current = context;

            if (context.state === 'suspended') {
                await context.resume();
            }

            const source = context.createMediaStreamSource(stream);
            const gainNode = context.createGain();
            gainNode.gain.value = gain;
            gainNodeRef.current = gainNode;

            const analyser = context.createAnalyser();
            analyser.fftSize = FFT_SIZE;

            source.connect(gainNode);
            gainNode.connect(analyser);
            analyserRef.current = analyser;

            analyseAudio();
        } catch (err) {
            if (err instanceof Error) {
                if (err.name !== 'NotAllowedError' && err.name !== 'PermissionDeniedError') {
                    console.error("Audio Setup Error:", err);
                }
                onErrorRef.current(err);
            } else {
                onErrorRef.current(new Error('Unknown audio setup error'));
            }
        }
    };

    setupAudio();

    return cleanup;
  }, [analyseAudio, gain, inputStream]); // Dependencies are now stable
};
