
import { useState } from 'react';
import { Song, Note as NoteType } from '../types';
import { TWINKLE_TWINKLE, HAPPY_BIRTHDAY } from '../constants';
import { transcribeSheetMusic, generateSongFromPrompt } from '../services/geminiService';

export const useSongs = () => {
  const [songs, setSongs] = useState<Song[]>([TWINKLE_TWINKLE, HAPPY_BIRTHDAY]);
  const [activeSong, setActiveSong] = useState<Song>(songs[0]);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [transcriptionError, setTranscriptionError] = useState<string | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [generationError, setGenerationError] = useState<string | null>(null);

  const handleSongChange = (songName: string) => {
    const song = songs.find(s => s.name === songName);
    if (song) setActiveSong(song);
  };

  const handleFileUpload = async (file: File) => {
    setIsTranscribing(true);
    setTranscriptionError(null);
    try {
      const transcribedSong = await transcribeSheetMusic(file);
      setSongs(prev => [...prev, transcribedSong]);
      setActiveSong(transcribedSong);
    } catch (err: any) {
      setTranscriptionError(err.message || "Failed to transcribe sheet music.");
    } finally {
      setIsTranscribing(false);
    }
  };

  const handleGenerateSong = async (prompt: string) => {
      setIsGenerating(true);
      setGenerationError(null);
      try {
          const generatedSong = await generateSongFromPrompt(prompt);
          setSongs(prev => [...prev, generatedSong]);
          setActiveSong(generatedSong);
      } catch (err: any) {
          setGenerationError(err.message || "Failed to generate song.");
      } finally {
          setIsGenerating(false);
      }
  };

  return {
    songs,
    activeSong,
    handleSongChange,
    handleFileUpload,
    handleGenerateSong,
    isTranscribing,
    transcriptionError,
    isGenerating,
    generationError
  };
};
