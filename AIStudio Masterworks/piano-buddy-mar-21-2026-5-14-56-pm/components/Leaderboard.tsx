
import React, { useState, useMemo } from 'react';
import { LeaderboardEntry } from '../types';

interface LeaderboardProps {
  entries: LeaderboardEntry[];
  isOpen: boolean;
  onClose: () => void;
  activeSongName?: string;
}

export const Leaderboard: React.FC<LeaderboardProps> = ({ entries, isOpen, onClose, activeSongName }) => {
  const [filterType, setFilterType] = useState<'Human' | 'AI'>('AI');
  const [filterSong, setFilterSong] = useState<string>(activeSongName || 'All');

  const uniqueSongs = useMemo(() => {
    const songs = new Set(entries.map(e => e.songName));
    return ['All', ...Array.from(songs)];
  }, [entries]);

  const filteredEntries = useMemo(() => {
    return entries
      .filter(e => e.playerType === filterType)
      .filter(e => filterSong === 'All' || e.songName === filterSong)
      .sort((a, b) => b.score - a.score); // Sort by score descending
  }, [entries, filterType, filterSong]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 bg-black bg-opacity-90 z-50 flex items-center justify-center p-4 backdrop-blur-sm animate-fade-in">
      <div className="bg-gray-800 rounded-xl shadow-2xl w-full max-w-4xl flex flex-col border border-gray-700 max-h-[80vh]">
        <div className="flex items-center justify-between p-6 border-b border-gray-700 bg-gray-900 rounded-t-xl">
          <h2 className="text-2xl font-bold text-white flex items-center gap-2">
            <span className="text-purple-500">🏆</span> Leaderboard
          </h2>
          <button onClick={onClose} className="text-gray-400 hover:text-white transition-colors text-2xl leading-none">&times;</button>
        </div>

        <div className="p-4 bg-gray-800 border-b border-gray-700 flex flex-wrap gap-4 items-center justify-between">
          <div className="flex bg-gray-700 rounded-lg p-1">
             <button 
                onClick={() => setFilterType('Human')}
                className={`px-4 py-1.5 rounded-md text-sm font-bold transition-all ${filterType === 'Human' ? 'bg-purple-600 text-white shadow' : 'text-gray-400 hover:text-white'}`}
             >
                Human
             </button>
             <button 
                onClick={() => setFilterType('AI')}
                className={`px-4 py-1.5 rounded-md text-sm font-bold transition-all ${filterType === 'AI' ? 'bg-blue-600 text-white shadow' : 'text-gray-400 hover:text-white'}`}
             >
                AI Benchmark
             </button>
          </div>

          <div className="flex items-center gap-2">
            <label className="text-sm text-gray-400">Song:</label>
            <select 
                value={filterSong} 
                onChange={(e) => setFilterSong(e.target.value)}
                className="bg-gray-700 text-white text-sm rounded px-2 py-1 border border-gray-600 focus:outline-none focus:border-purple-500"
            >
                {uniqueSongs.map(s => <option key={s} value={s}>{s}</option>)}
            </select>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-0">
            {filteredEntries.length === 0 ? (
                <div className="p-8 text-center text-gray-500">
                    No records found for this category yet.
                </div>
            ) : (
                <table className="w-full text-left border-collapse">
                    <thead className="bg-gray-700 text-gray-300 text-sm sticky top-0">
                        <tr>
                            <th className="p-4 font-semibold">Rank</th>
                            <th className="p-4 font-semibold">Song</th>
                            <th className="p-4 font-semibold">Score / Accuracy</th>
                            {filterType === 'AI' && <th className="p-4 font-semibold">Algorithm</th>}
                            <th className="p-4 font-semibold">Duration Match</th>
                            <th className="p-4 font-semibold text-right">Date</th>
                        </tr>
                    </thead>
                    <tbody className="text-sm divide-y divide-gray-700">
                        {filteredEntries.map((entry, index) => (
                            <tr key={entry.id} className="hover:bg-gray-700/50 transition-colors">
                                <td className="p-4 font-mono text-gray-400 w-16">
                                    {index === 0 ? '🥇' : index === 1 ? '🥈' : index === 2 ? '🥉' : `#${index + 1}`}
                                </td>
                                <td className="p-4 text-white font-medium">{entry.songName}</td>
                                <td className="p-4">
                                    <div className="flex flex-col">
                                        <span className="text-lg font-bold text-white">{filterType === 'Human' ? entry.score : `${entry.accuracy}%`}</span>
                                        {filterType === 'Human' && <span className="text-xs text-gray-400">{entry.accuracy}% Acc</span>}
                                    </div>
                                </td>
                                {filterType === 'AI' && (
                                    <td className="p-4">
                                        <span className={`text-xs px-2 py-1 rounded font-mono ${
                                            entry.algorithm === 'hps' ? 'bg-purple-900 text-purple-200' :
                                            entry.algorithm === 'yin' ? 'bg-blue-900 text-blue-200' :
                                            'bg-gray-700 text-gray-300'
                                        }`}>
                                            {entry.algorithm || 'Unknown'}
                                        </span>
                                    </td>
                                )}
                                <td className="p-4">
                                    <div className="w-full bg-gray-700 rounded-full h-2 max-w-[100px] mb-1">
                                        <div 
                                            className={`h-2 rounded-full ${entry.durationAccuracy > 80 ? 'bg-green-500' : entry.durationAccuracy > 50 ? 'bg-yellow-500' : 'bg-red-500'}`} 
                                            style={{width: `${entry.durationAccuracy}%`}}
                                        />
                                    </div>
                                    <span className="text-xs text-gray-400">{entry.durationAccuracy.toFixed(1)}%</span>
                                </td>
                                <td className="p-4 text-right text-gray-500 text-xs">
                                    {new Date(entry.date).toLocaleDateString()}
                                </td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            )}
        </div>
      </div>
    </div>
  );
};
