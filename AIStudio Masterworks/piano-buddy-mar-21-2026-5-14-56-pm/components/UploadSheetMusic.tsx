
import React, { useRef, useState } from 'react';

interface UploadSheetMusicProps {
    onFileUpload: (file: File) => void;
    isTranscribing: boolean;
    error: string | null;
}

export const UploadSheetMusic: React.FC<UploadSheetMusicProps> = ({ onFileUpload, isTranscribing, error }) => {
    const fileInputRef = useRef<HTMLInputElement>(null);
    const [fileName, setFileName] = useState<string | null>(null);

    const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
        const file = event.target.files?.[0];
        if (file) {
            setFileName(file.name);
            onFileUpload(file);
        }
    };

    const handleClick = () => {
        fileInputRef.current?.click();
    };

    return (
        <div className="bg-gray-800 p-4 rounded-lg shadow-lg flex flex-col gap-4">
            <h2 className="text-xl font-bold text-purple-300 border-b border-gray-700 pb-2">Transcribe Music</h2>
            <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileChange}
                className="hidden"
                accept="image/png, image/jpeg, image/webp"
                disabled={isTranscribing}
            />
            <button
                onClick={handleClick}
                disabled={isTranscribing}
                className="w-full bg-purple-600 hover:bg-purple-700 text-white font-bold py-2 px-4 rounded-md transition duration-300 ease-in-out transform hover:scale-105 disabled:bg-purple-800 disabled:cursor-not-allowed"
            >
                {isTranscribing ? 'Transcribing...' : 'Upload Sheet Music'}
            </button>
            {fileName && !isTranscribing && <p className="text-sm text-gray-400 truncate">File: {fileName}</p>}
            {isTranscribing && (
                 <div className="flex items-center justify-center text-sm text-gray-400">
                    <svg className="animate-spin -ml-1 mr-3 h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                    </svg>
                    Processing...
                </div>
            )}
            {error && <p className="text-sm text-red-400">{error}</p>}
        </div>
    );
};
