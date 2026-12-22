import React, { useState } from 'react';

interface SongGeneratorProps {
    onGenerateSong: (prompt: string) => void;
    isGenerating: boolean;
    error: string | null;
}

export const SongGenerator: React.FC<SongGeneratorProps> = ({ onGenerateSong, isGenerating, error }) => {
    const [prompt, setPrompt] = useState<string>('');

    const handleSubmit = () => {
        if (prompt.trim() && !isGenerating) {
            onGenerateSong(prompt);
        }
    };
    
    const handleKeyDown = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
        if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            handleSubmit();
        }
    };

    return (
        <div className="bg-gray-800 p-4 rounded-lg shadow-lg flex flex-col gap-4">
            <h2 className="text-xl font-bold text-purple-300 border-b border-gray-700 pb-2">Generate with AI</h2>
            <p className="text-sm text-gray-400">Describe a song you'd like to play. For example, "a slow, dreamy melody".</p>
            <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={handleKeyDown}
                className="w-full bg-gray-700 border border-gray-600 rounded-md p-2 text-white focus:ring-purple-500 focus:border-purple-500 resize-none"
                rows={3}
                placeholder="e.g., a simple happy tune in C major"
                disabled={isGenerating}
                aria-label="Song generation prompt"
            />
            <button
                onClick={handleSubmit}
                disabled={isGenerating || !prompt.trim()}
                className="w-full bg-purple-600 hover:bg-purple-700 text-white font-bold py-2 px-4 rounded-md transition duration-300 ease-in-out transform hover:scale-105 disabled:bg-purple-800 disabled:cursor-not-allowed disabled:transform-none flex items-center justify-center"
            >
                {isGenerating ? (
                    <>
                        <svg className="animate-spin -ml-1 mr-3 h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                            <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                            <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                        </svg>
                        Generating...
                    </>
                ) : (
                    'Generate Song'
                )}
            </button>
            {error && <p className="text-sm text-red-400">{error}</p>}
        </div>
    );
};
