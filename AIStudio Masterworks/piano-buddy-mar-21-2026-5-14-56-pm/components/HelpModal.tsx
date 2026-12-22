
import React from 'react';

interface HelpModalProps {
  onClose: () => void;
}

export const HelpModal: React.FC<HelpModalProps> = ({ onClose }) => {
  return (
    <div className="fixed inset-0 bg-black bg-opacity-90 flex items-center justify-center z-50 p-4 backdrop-blur-sm animate-fade-in">
      <div className="bg-gray-800 p-8 rounded-xl shadow-2xl max-w-2xl w-full relative max-h-[90vh] overflow-y-auto border border-gray-700">
        <button onClick={onClose} className="absolute top-4 right-4 text-gray-400 hover:text-white text-2xl">&times;</button>
        
        <h2 className="text-3xl font-bold text-white mb-2">Piano Buddy Goal</h2>
        <p className="text-lg text-purple-300 mb-6 italic">
            "To be a rugged, adaptive app you could put on an iPad, toss up on a piano at a bar, and make a game of it which even non-professionals would enjoy playing."
        </p>

        <div className="space-y-6 text-gray-300">
            <section>
                <h3 className="text-xl font-bold text-white mb-2 flex items-center gap-2">
                    <span className="bg-green-600 w-2 h-6 rounded-full"></span> 
                    Game Modes
                </h3>
                <ul className="list-disc pl-5 space-y-2">
                    <li><strong className="text-white">Play Mode:</strong> Hit "Start" and play the notes on your real piano (or whistle!) as they hit the line.</li>
                    <li><strong className="text-white">Autopilot:</strong> The app plays the song for you. Use this to listen to the melody or test audio output.</li>
                    <li><strong className="text-white">Loopback Test:</strong> Connects the app's audio output directly to its input. Use this to benchmark detection accuracy without a real microphone.</li>
                </ul>
            </section>

            <section>
                <h3 className="text-xl font-bold text-white mb-2 flex items-center gap-2">
                    <span className="bg-blue-600 w-2 h-6 rounded-full"></span> 
                    Calibration & Setup
                </h3>
                <p className="mb-2">Click <strong>"Calibrate & Benchmark"</strong> to fine-tune the microphone.</p>
                <ul className="list-disc pl-5 space-y-2">
                    <li><strong className="text-white">Detection Algorithms:</strong>
                        <ul className="list-circle pl-5 mt-1 text-sm text-gray-400">
                            <li><strong>Fast (Peak):</strong> Simple frequency lookup. Good for strong, clear signals.</li>
                            <li><strong>Accurate (HPS):</strong> Harmonic Product Spectrum. Best for piano as it ignores overtones.</li>
                            <li><strong>Vocal (YIN):</strong> Pitch tracking algorithm ideal for voice/whistling.</li>
                        </ul>
                    </li>
                    <li><strong className="text-white">Visual Benchmark:</strong> Runs the game in autopilot + loopback mode. If you see "Perfect" hits, your detection settings are good! If you see "Late", adjust the delay or threshold.</li>
                </ul>
            </section>

             <section>
                <h3 className="text-xl font-bold text-white mb-2 flex items-center gap-2">
                    <span className="bg-purple-600 w-2 h-6 rounded-full"></span> 
                    Features
                </h3>
                 <ul className="list-disc pl-5 space-y-2">
                    <li><strong>AI Song Generation:</strong> Type "sad slow jazz" and Gemini will compose a track for you.</li>
                    <li><strong>Sheet Music Transcription:</strong> Upload an image of sheet music to convert it into a playable level.</li>
                    <li><strong>Rolling Spectrogram:</strong> Visualizes the audio frequencies in real-time background.</li>
                </ul>
            </section>
        </div>

        <div className="mt-8 pt-4 border-t border-gray-700 flex justify-center">
            <button 
                onClick={onClose}
                className="bg-purple-600 hover:bg-purple-700 text-white font-bold py-2 px-8 rounded-full transition-colors"
            >
                Got it!
            </button>
        </div>
      </div>
    </div>
  );
};
