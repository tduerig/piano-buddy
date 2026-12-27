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
export type {
  AcousticDebugCandidate,
  AcousticDebugFrame,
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
