
import { useRef, useCallback, useState } from 'react';
import { NOTE_TO_FREQ } from '../constants';
import { InstrumentType } from '../types';

export const useSynth = () => {
  const audioContextRef = useRef<AudioContext | null>(null);
  const activeNodesRef = useRef<Map<string, { oscs: (OscillatorNode | AudioBufferSourceNode)[]; nodes: AudioNode[] }>>(new Map());
  const noiseNodeRef = useRef<{ source: AudioBufferSourceNode; gain: GainNode } | null>(null);
  
  // Audio Graph Refs
  const voiceRootRef = useRef<GainNode | null>(null); // All voices connect here
  const speakerGainRef = useRef<GainNode | null>(null); // Controls volume to speakers
  const loopbackDestRef = useRef<MediaStreamAudioDestinationNode | null>(null); // Output to detector

  const [instrument, setInstrument] = useState<InstrumentType>('piano');
  const [loopbackStream, setLoopbackStream] = useState<MediaStream | null>(null);

  const initContext = useCallback(() => {
    if (audioContextRef.current) {
        if (audioContextRef.current.state === 'suspended') {
            audioContextRef.current.resume();
        }
        return audioContextRef.current;
    }
    
    const ContextClass = (window.AudioContext || (window as any).webkitAudioContext);
    if (!ContextClass) return null;
    
    const context = new ContextClass();
    audioContextRef.current = context;
    
    // 1. Create Root Node (Pre-Mixer)
    const voiceRoot = context.createGain();
    voiceRoot.gain.value = 0.8; // Healthy signal level
    voiceRootRef.current = voiceRoot;

    // 2. Create Loopback (Always Clean, Always On)
    const loopbackDest = context.createMediaStreamDestination();
    voiceRoot.connect(loopbackDest);
    loopbackDestRef.current = loopbackDest;
    setLoopbackStream(loopbackDest.stream);

    // 3. Create Speaker Output (Controllable)
    const speakerGain = context.createGain();
    speakerGain.gain.value = 1.0; // Default On
    voiceRoot.connect(speakerGain);
    speakerGain.connect(context.destination);
    speakerGainRef.current = speakerGain;

    return context;
  }, []);

  const setSilentNode = useCallback((isSilent: boolean) => {
      const context = initContext(); // Ensure initialized
      if (!context || !speakerGainRef.current) return;

      const now = context.currentTime;
      // Smooth transition to avoid clicking
      speakerGainRef.current.gain.setTargetAtTime(isSilent ? 0 : 1.0, now, 0.05);
  }, [initContext]);

  const createPinkNoiseBuffer = (context: AudioContext) => {
    const bufferSize = context.sampleRate * 2;
    const buffer = context.createBuffer(1, bufferSize, context.sampleRate);
    const data = buffer.getChannelData(0);
    
    let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    for (let i = 0; i < bufferSize; i++) {
        const white = Math.random() * 2 - 1;
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.96900 * b2 + white * 0.1538520;
        b3 = 0.86650 * b3 + white * 0.3104856;
        b4 = 0.55000 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.0168980;
        data[i] = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362;
        data[i] *= 0.11; 
        b6 = white * 0.115926;
    }
    return buffer;
  };

  const setNoiseLevel = useCallback((level: number) => {
    const context = initContext();
    if (!context || !voiceRootRef.current) return;

    if (!noiseNodeRef.current) {
        const buffer = createPinkNoiseBuffer(context);
        const noiseSource = context.createBufferSource();
        noiseSource.buffer = buffer;
        noiseSource.loop = true;
        
        const noiseGain = context.createGain();
        noiseSource.connect(noiseGain);
        noiseGain.connect(voiceRootRef.current); // Connect to root so loopback hears it too
        
        noiseSource.start();
        noiseNodeRef.current = { source: noiseSource, gain: noiseGain };
    }

    if (noiseNodeRef.current) {
        noiseNodeRef.current.gain.gain.setTargetAtTime(level, context.currentTime, 0.2);
    }
  }, [initContext]);

  const stopTone = useCallback((noteName: string) => {
     const context = audioContextRef.current;
     const nodeData = activeNodesRef.current.get(noteName);
     if (!context || !nodeData) return;

     const { oscs, nodes } = nodeData;
     const now = context.currentTime;
     
     const envelopeGain = nodes.find(n => n instanceof GainNode) as GainNode;

     if (envelopeGain) {
         try {
             envelopeGain.gain.cancelScheduledValues(now);
             const currentVal = envelopeGain.gain.value;
             // Clamp to avoid exponentialRampToValueAtTime error
             const safeStartVal = Math.max(currentVal, 0.0001);
             envelopeGain.gain.setValueAtTime(safeStartVal, now);
             envelopeGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.2);
         } catch (e) {
             console.error("Error stopping tone envelope:", e);
         }
     }

     oscs.forEach(osc => {
         try {
             osc.stop(now + 0.25);
         } catch (e) { /* already stopped */ }
     });
     
     setTimeout(() => {
        if (activeNodesRef.current.get(noteName) === nodeData) {
            activeNodesRef.current.delete(noteName);
        }
     }, 300);

  }, []);

  const startTone = useCallback((noteName: string) => {
    const context = initContext();
    if (!context || !voiceRootRef.current) return;

    if (context.state === 'suspended') context.resume().catch(console.error);
    if (activeNodesRef.current.has(noteName)) stopTone(noteName);

    const freq = NOTE_TO_FREQ[noteName];
    if (!freq) return;

    const now = context.currentTime;
    const oscs: OscillatorNode[] = [];
    const nodes: AudioNode[] = []; 

    const createVoice = () => {
        const voiceGain = context.createGain();
        voiceGain.connect(voiceRootRef.current!);
        nodes.push(voiceGain);
        return voiceGain;
    };

    if (instrument === 'piano') {
        const voiceGain = createVoice();
        
        voiceGain.gain.setValueAtTime(0.001, now); 
        voiceGain.gain.linearRampToValueAtTime(0.6, now + 0.015); 
        voiceGain.gain.exponentialRampToValueAtTime(0.4, now + 0.1);
        
        const osc1 = context.createOscillator();
        osc1.type = 'triangle';
        osc1.frequency.value = freq;
        osc1.connect(voiceGain);
        oscs.push(osc1);

        const osc2 = context.createOscillator();
        osc2.type = 'sawtooth';
        osc2.frequency.value = freq;
        osc2.detune.value = 5; 
        const osc2Gain = context.createGain();
        osc2Gain.gain.value = 0.2; 
        osc2.connect(osc2Gain);
        osc2Gain.connect(voiceGain);
        oscs.push(osc2);
        nodes.push(osc2Gain);

        const osc3 = context.createOscillator();
        osc3.type = 'sine';
        osc3.frequency.value = freq; 
        const osc3Gain = context.createGain();
        osc3Gain.gain.value = 0.3;
        osc3.connect(osc3Gain);
        osc3Gain.connect(voiceGain);
        oscs.push(osc3);
        nodes.push(osc3Gain);

    } else if (instrument === 'whistle') {
        const voiceGain = createVoice();
        voiceGain.gain.setValueAtTime(0.001, now);
        voiceGain.gain.linearRampToValueAtTime(0.5, now + 0.1);
        
        const osc1 = context.createOscillator();
        osc1.type = 'sine';
        osc1.frequency.value = freq;
        
        const lfo = context.createOscillator();
        lfo.type = 'sine';
        lfo.frequency.value = 5; 
        const lfoGain = context.createGain();
        lfoGain.gain.value = 15;
        lfo.connect(lfoGain);
        lfoGain.connect(osc1.frequency);
        lfo.start(now);
        oscs.push(lfo);

        osc1.connect(voiceGain);
        oscs.push(osc1);
        nodes.push(lfoGain);

    } else if (instrument === 'trumpet') {
        const voiceGain = createVoice();

        const filter = context.createBiquadFilter();
        filter.type = 'lowpass';
        filter.Q.value = 2; 
        filter.connect(voiceGain);
        nodes.push(filter);

        filter.frequency.setValueAtTime(freq, now); 
        filter.frequency.linearRampToValueAtTime(freq * 5, now + 0.05);
        filter.frequency.exponentialRampToValueAtTime(freq * 2, now + 0.5);

        voiceGain.gain.setValueAtTime(0.001, now);
        voiceGain.gain.linearRampToValueAtTime(0.5, now + 0.05);
        voiceGain.gain.exponentialRampToValueAtTime(0.4, now + 0.2);

        const osc1 = context.createOscillator();
        osc1.type = 'sawtooth';
        osc1.frequency.value = freq;
        osc1.connect(filter);
        oscs.push(osc1);

    } else if (instrument === 'synth-pop') {
        const voiceGain = createVoice();
        voiceGain.gain.setValueAtTime(0.001, now);
        voiceGain.gain.linearRampToValueAtTime(0.5, now + 0.01);
        voiceGain.gain.exponentialRampToValueAtTime(0.2, now + 0.2);

        const osc1 = context.createOscillator();
        osc1.type = 'square';
        osc1.frequency.value = freq;
        
        const filter = context.createBiquadFilter();
        filter.type = 'lowpass';
        filter.frequency.value = freq * 4;
        filter.connect(voiceGain);
        nodes.push(filter);
        
        osc1.connect(filter);
        oscs.push(osc1);

    } else if (instrument === 'synth-electro') {
        const voiceGain = createVoice();
        voiceGain.gain.setValueAtTime(0.001, now);
        voiceGain.gain.linearRampToValueAtTime(0.5, now + 0.02);
        
        const osc1 = context.createOscillator();
        osc1.type = 'sawtooth';
        osc1.frequency.value = freq;
        osc1.detune.value = -15;
        osc1.connect(voiceGain);
        oscs.push(osc1);

        const osc2 = context.createOscillator();
        osc2.type = 'sawtooth';
        osc2.frequency.value = freq;
        osc2.detune.value = 15;
        osc2.connect(voiceGain);
        oscs.push(osc2);
    }

    oscs.forEach(osc => osc.start(now));
    activeNodesRef.current.set(noteName, { oscs, nodes });
  }, [initContext, stopTone, instrument]);

  return { startTone, stopTone, setNoiseLevel, initContext, instrument, setInstrument, loopbackStream, setSilentNode };
};
