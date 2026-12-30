export interface NativeDspBackendInfo {
  platform: string;
  accelerated: boolean;
  engineName: string;
  simd: string;
}

export interface NativeQaClipExportResult {
  wavPath: string;
  jsonPath: string;
  durationSec: number;
  sampleCount: number;
  sampleRate: number;
}

export interface PianoDspNativeModule {
  getBackendInfo(): NativeDspBackendInfo;
  configureCqt(sampleRate: number, a4Hz: number, hopSize: number): boolean;
  resetCqt(): void;
  /** Writes 6*243 CQT arrays + 5 scalars contiguously into outPacked (length >= 1463) */
  analyzeCqtInto(ringLinear8192: Float32Array, outPacked: Float32Array): boolean;
  /** Uploads & pre-transposes frozen neural backbone weights once (6 args) */
  setNeuralWeights(
    w1: Float32Array,
    b1: Float32Array,
    wLat: Float32Array,
    bLat: Float32Array,
    wOut: Float32Array,
    bOut: Float32Array,
  ): boolean;
  /** Runs cached neural backbone forward pass into outProbs (3 args, zero-copy) */
  runNeuralForwardInto(
    features: Float32Array,
    pitchBias: Float32Array,
    outProbs: Float32Array,
  ): boolean;
  /** Optional Tier 1 Causal GRU native acceleration hooks */
  setTier1NeuralWeights?: (
    w1: Float32Array,
    b1: Float32Array,
    wLat: Float32Array,
    bLat: Float32Array,
    wGruX: Float32Array,
    bGruX: Float32Array,
    wGruH: Float32Array,
    bGruH: Float32Array,
    wPost: Float32Array,
    bPost: Float32Array,
    wOut: Float32Array,
    bOut: Float32Array,
  ) => boolean;
  runTier1NeuralForwardInto?: (
    features: Float32Array,
    gruStateInOut: Float32Array,
    pitchBias: Float32Array,
    outProbs: Float32Array,
  ) => boolean;
  appendQaPcm(samples: Float32Array, length: number, sampleRate: number): void;
  startQaSessionRecording(sampleRate: number): void;
  stopQaSessionRecording(): void;
  exportQaClip(
    seconds: number,
    metadataJson: string,
    useSessionBuffer: boolean,
  ): Promise<NativeQaClipExportResult>;
}

let cachedNativeModule: PianoDspNativeModule | null | undefined;

function resolveNativePianoDsp(): PianoDspNativeModule | null {
  if (cachedNativeModule !== undefined) {
    return cachedNativeModule;
  }

  // Fast JSI global lookup (Expo SDK 52+ registers Expo modules on globalThis.expo.modules)
  const g = globalThis as unknown as {
    expo?: { modules?: Record<string, unknown> };
    __DEV__?: boolean;
  };
  if (g?.expo?.modules?.PianoDsp) {
    cachedNativeModule = g.expo.modules.PianoDsp as PianoDspNativeModule;
    return cachedNativeModule;
  }

  // Only require expo-modules-core inside React Native / Expo runtimes (never in Node-only Jest tests)
  if (typeof g?.__DEV__ !== 'undefined') {
    try {
      // eslint-disable-next-line @typescript-eslint/no-require-imports
      const expoCore = require('expo-modules-core') as {
        requireOptionalNativeModule?: <T>(name: string) => T | null;
      };
      if (typeof expoCore?.requireOptionalNativeModule === 'function') {
        cachedNativeModule = expoCore.requireOptionalNativeModule<PianoDspNativeModule>('PianoDsp');
        return cachedNativeModule;
      }
    } catch {
      // Fallback to JS engine cleanly
    }
  }

  cachedNativeModule = null;
  return null;
}

export function isNativePianoDspAvailable(): boolean {
  return resolveNativePianoDsp() !== null;
}

export function getNativeDspBackendInfo(): NativeDspBackendInfo {
  const native = resolveNativePianoDsp();
  if (!native) {
    return {
      platform: 'js',
      accelerated: false,
      engineName: 'TypeScript CQT + Neural JS',
      simd: 'scalar',
    };
  }
  try {
    return native.getBackendInfo();
  } catch {
    return {
      platform: 'js',
      accelerated: false,
      engineName: 'TypeScript CQT + Neural JS',
      simd: 'scalar',
    };
  }
}

export function getNativePianoDspModule(): PianoDspNativeModule | null {
  return resolveNativePianoDsp();
}
