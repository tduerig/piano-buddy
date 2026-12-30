export { AcousticPolyphonicEngine } from './harmonicOnsetEstimator';
export {
  CQT_BASE_MIDI,
  CQT_BINS_PER_OCTAVE,
  CQT_BINS_PER_SEMITONE,
  CQT_NUM_BINS,
  CQT_TOP_MIDI,
  LogFreqCqtAnalyzer,
} from './logFreqCqt';
export type { CqtAnalysisResult } from './logFreqCqt';
export { MAX_SOLVER_CANDIDATES, SparseHarmonicSolver } from './sparseHarmonicSolver';
export type { SolverCandidateInput, SparseSolverResult } from './sparseHarmonicSolver';
export {
  BackgroundAutoGainController,
  DEFAULT_CLASSIC_PIANO_SYNTH,
  InstrumentProfileLearner,
  classifyInstrumentTimbre,
  createDefaultInstrumentProfile,
  harmonicCosineSimilarity,
} from './instrumentProfile';
export type {
  BackgroundAutoGainDecision,
  LearnedInstrumentProfile,
  SynthTimbreParams,
  TimbreHarmonics6,
  TimbreHarmonics8,
} from './instrumentProfile';
export {
  NeuralPolyphonicHead,
} from './neuralPolyphonicHead';
export type {
  LinearInputAdapterSnapshot,
  NativeNeuralRunner,
  NeuralAdapterTelemetry,
  NeuralInferenceOutput,
  OnlineAdaptationResult,
} from './neuralPolyphonicHead';
export { NeuralPrimaryDecoder } from './neuralPrimaryDecoder';
export type { NeuralDecoderConfig } from './neuralPrimaryDecoder';
export {
  NEURAL_GRU_DIM,
  NEURAL_H1_DIM,
  NEURAL_H2_DIM,
  NEURAL_H3_DIM,
  NEURAL_IN_DIM,
  NEURAL_LAT_OFFSETS,
  NEURAL_LAT_TAPS,
  NEURAL_MIN_MIDI,
  NEURAL_NUM_PITCHES,
  NEURAL_OUT_DIM,
  NEURAL_POST_OFFSETS,
  NEURAL_POST_TAPS,
  PRETRAINED_NEURAL_WEIGHTS,
} from './neuralWeights';
export type { TrainedNeuralWeights } from './neuralWeights';
export {
  QaSessionRecorder,
  encodePcm16Wav,
  extractEmbeddedWavMetadata,
} from './qaSessionRecorder';
export type {
  QaBundleMetadata,
  QaClipExportOutcome,
  QaLoggedEvent,
} from './qaSessionRecorder';
export type {
  AcousticDebugCandidate,
  AcousticDebugFrame,
  AcousticDecoderMode,
  ActiveDetectedNote,
  CqtFrameSnapshot,
  CqtHarmonicConfig,
  CqtVoiceNoteEvent,
  DetectedVoiceEvent,
  DspFrameSnapshot,
  EchoGuardLevel,
  InstrumentLockProfile,
  MidiNoteEvent,
  VoiceFilterMode,
} from './types';
