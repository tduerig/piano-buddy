import { requireOptionalNativeModule } from 'expo-modules-core';
import type { EventSubscription } from 'expo-modules-core';

export interface NativeMidiMessageEvent {
  status: number;
  data1: number;
  data2: number;
  deviceName: string;
}

export interface NativeMidiDevicesEvent {
  devices: string[];
}

export interface NativeMidiDiagnostics {
  platform: string;
  listening: boolean;
  sourceCount: number;
  connectedDevices: string[];
  allEndpoints: string[];
  clientStatus: number;
  portStatus: number;
  notifyCount: number;
  lastNotify: string;
  messageCount: number;
}

interface PianoMidiNativeModule {
  startListening: () => Promise<string[]>;
  stopListening: () => Promise<void>;
  getConnectedDevices: () => Promise<string[]>;
  rescanDevices?: () => Promise<string[]>;
  getDiagnostics?: () => Promise<NativeMidiDiagnostics>;
  addListener: <T>(eventName: string, listener: (event: T) => void) => EventSubscription;
}

const nativeMod = requireOptionalNativeModule<PianoMidiNativeModule>('PianoMidi');

export function isNativePianoMidiAvailable(): boolean {
  return nativeMod !== null;
}

export async function startNativeMidiListening(): Promise<string[]> {
  if (!nativeMod) return [];
  try {
    return await nativeMod.startListening();
  } catch {
    return [];
  }
}

export async function stopNativeMidiListening(): Promise<void> {
  if (!nativeMod) return;
  try {
    await nativeMod.stopListening();
  } catch {
    // ignore cleanup errors
  }
}

export async function getConnectedMidiDevices(): Promise<string[]> {
  if (!nativeMod) return [];
  try {
    return await nativeMod.getConnectedDevices();
  } catch {
    return [];
  }
}

export async function rescanNativeMidiDevices(): Promise<string[]> {
  if (!nativeMod) return [];
  try {
    if (typeof nativeMod.rescanDevices === 'function') {
      return await nativeMod.rescanDevices();
    }
    return await nativeMod.getConnectedDevices();
  } catch {
    return [];
  }
}

export async function getNativeMidiDiagnostics(): Promise<NativeMidiDiagnostics | null> {
  if (!nativeMod || typeof nativeMod.getDiagnostics !== 'function') return null;
  try {
    return await nativeMod.getDiagnostics();
  } catch {
    return null;
  }
}

export function addNativeMidiMessageListener(
  listener: (event: NativeMidiMessageEvent) => void,
): EventSubscription | null {
  if (!nativeMod) return null;
  try {
    return nativeMod.addListener<NativeMidiMessageEvent>('onMidiMessage', listener);
  } catch {
    return null;
  }
}

export function addNativeMidiDevicesListener(
  listener: (event: NativeMidiDevicesEvent) => void,
): EventSubscription | null {
  if (!nativeMod) return null;
  try {
    return nativeMod.addListener<NativeMidiDevicesEvent>('onDevicesChanged', listener);
  } catch {
    return null;
  }
}

export { MidiSustainState } from './sustainState';
