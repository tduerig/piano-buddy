import { requireOptionalNativeModule, type EventSubscription } from 'expo-modules-core';

export interface NativeMidiMessageEvent {
  status: number;
  data1: number;
  data2: number;
  deviceName: string;
}

export interface NativeMidiDevicesEvent {
  devices: string[];
}

interface ExpoCoreMidiNativeModule {
  startListening(): Promise<string[]>;
  stopListening(): Promise<void>;
  getConnectedDevices(): Promise<string[]>;
  addListener(
    eventName: 'onMidiMessage',
    listener: (event: NativeMidiMessageEvent) => void,
  ): EventSubscription;
  addListener(
    eventName: 'onDevicesChanged',
    listener: (event: NativeMidiDevicesEvent) => void,
  ): EventSubscription;
}

const nativeModule = requireOptionalNativeModule<ExpoCoreMidiNativeModule>('ExpoCoreMidi');

export function isNativeCoreMidiAvailable(): boolean {
  return nativeModule !== null;
}

export async function startNativeMidiListening(): Promise<string[]> {
  if (!nativeModule) return [];
  try {
    return await nativeModule.startListening();
  } catch {
    return [];
  }
}

export async function stopNativeMidiListening(): Promise<void> {
  if (!nativeModule) return;
  try {
    await nativeModule.stopListening();
  } catch {
    // ignore cleanup error
  }
}

export async function getNativeMidiDevices(): Promise<string[]> {
  if (!nativeModule) return [];
  try {
    return await nativeModule.getConnectedDevices();
  } catch {
    return [];
  }
}

export function addNativeMidiMessageListener(
  listener: (event: NativeMidiMessageEvent) => void,
): EventSubscription | null {
  if (!nativeModule) return null;
  return nativeModule.addListener('onMidiMessage', listener);
}

export function addNativeMidiDevicesListener(
  listener: (event: NativeMidiDevicesEvent) => void,
): EventSubscription | null {
  if (!nativeModule) return null;
  return nativeModule.addListener('onDevicesChanged', listener);
}
