import { GoogleGenAI, Type } from "@google/genai";
import { Song, SimpleNote } from '../types';

const fileToGenerativePart = async (file: File) => {
  const base64EncodedDataPromise = new Promise<string>((resolve) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve((reader.result as string).split(',')[1]);
    reader.readAsDataURL(file);
  });
  return {
    inlineData: { data: await base64EncodedDataPromise, mimeType: file.type },
  };
};

export const transcribeSheetMusic = async (file: File): Promise<Song> => {
    if (!process.env.API_KEY) {
        throw new Error("API_KEY environment variable not set");
    }
  const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
  const imagePart = await fileToGenerativePart(file);

  const response = await ai.models.generateContent({
    model: "gemini-2.5-pro",
    contents: {
        parts: [
            imagePart,
            { text: "Transcribe this sheet music. Identify the notes and their timing. Provide the output as a JSON object." }
        ]
    },
    config: {
        responseMimeType: "application/json",
        responseSchema: {
            type: Type.OBJECT,
            properties: {
                songName: {
                    type: Type.STRING,
                    description: "The name of the song, if identifiable. Otherwise, generate a descriptive name like 'Transcribed Melody'."
                },
                notes: {
                    type: Type.ARRAY,
                    items: {
                        type: Type.OBJECT,
                        properties: {
                            name: { type: Type.STRING, description: "The note name, e.g., 'C4', 'F#5'." },
                            time: { type: Type.NUMBER, description: "The start time of the note in seconds from the beginning." },
                            duration: { type: Type.NUMBER, description: "The duration of the note in seconds." }
                        },
                        required: ["name", "time", "duration"]
                    }
                }
            },
            required: ["songName", "notes"]
        },
    }
  });

  const jsonString = response.text.trim();
  const parsedResponse = JSON.parse(jsonString);
  
  // Basic validation
  if (!parsedResponse.songName || !Array.isArray(parsedResponse.notes)) {
      throw new Error("Invalid response format from API");
  }

  return {
      name: parsedResponse.songName,
      notes: parsedResponse.notes as SimpleNote[]
  };
};

export const generateSongFromPrompt = async (prompt: string): Promise<Song> => {
    if (!process.env.API_KEY) {
        throw new Error("API_KEY environment variable not set");
    }
    const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

    const fullPrompt = `You are an expert musical composer specializing in creating simple, beautiful piano melodies for beginners. Based on the user's request, generate a short song.

User Request: "${prompt}"

Your composition should be:
- Melodically clear and easy to follow.
- Rhythmically simple, using basic note durations.
- Contained within a beginner-friendly piano range (approximately C3 to C6).
- Musically coherent and fitting the user's description.

Provide the output as a single JSON object with a song name and a list of notes.`;

    const response = await ai.models.generateContent({
        model: "gemini-2.5-pro",
        contents: {
            parts: [{ text: fullPrompt }]
        },
        config: {
            responseMimeType: "application/json",
            responseSchema: {
                type: Type.OBJECT,
                properties: {
                    songName: {
                        type: Type.STRING,
                        description: "A creative name for the song based on the prompt. For example, 'Sad Waltz' or 'Sunny Day'."
                    },
                    notes: {
                        type: Type.ARRAY,
                        items: {
                            type: Type.OBJECT,
                            properties: {
                                name: { type: Type.STRING, description: "The note name, e.g., 'C4', 'F#5'." },
                                time: { type: Type.NUMBER, description: "The start time of the note in seconds from the beginning." },
                                duration: { type: Type.NUMBER, description: "The duration of the note in seconds." }
                            },
                            required: ["name", "time", "duration"]
                        }
                    }
                },
                required: ["songName", "notes"]
            },
        }
    });

    const jsonString = response.text.trim();
    const parsedResponse = JSON.parse(jsonString);

    if (!parsedResponse.songName || !Array.isArray(parsedResponse.notes)) {
        throw new Error("Invalid response format from API");
    }
    
    // Sort notes by time just in case the AI doesn't
    const sortedNotes = parsedResponse.notes.sort((a: SimpleNote, b: SimpleNote) => a.time - b.time);

    return {
        name: parsedResponse.songName,
        notes: sortedNotes as SimpleNote[]
    };
};