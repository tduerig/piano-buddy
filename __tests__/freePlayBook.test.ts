import {
  FreePlayBookRecorder,
  buildReplaySchedule,
  getBookPageCount,
  nextBookSongTitle,
  parseBookSongs,
  serializeBookSongs,
} from '../src/engine/freePlayBook';

describe('FreePlayBookRecorder (Multi-Page Kid Music Book)', () => {
  it('groups simultaneous strikes into a single chord beat and splits Treble/Bass at C4', () => {
    const rec = new FreePlayBookRecorder();
    rec.recordNoteOn(48, 1000); // C3 (bass)
    rec.recordNoteOn(60, 1025); // C4 (treble)
    rec.recordNoteOn(64, 1050); // E4 (treble)
    rec.recordNoteOn(67, 1070); // G4 (treble)

    const song = rec.toSheetSong();
    expect(song.notes).toHaveLength(4);
    expect(song.notes.every((n) => n.beat === 0)).toBe(true);
    expect(song.notes[0].hand).toBe('bass');
    expect(song.notes[1].hand).toBe('treble');
    expect(song.notes[2].hand).toBe('treble');
    expect(song.notes[3].hand).toBe('treble');
  });

  it('caps long thinking pauses so a 10-second break never creates blank empty pages', () => {
    const rec = new FreePlayBookRecorder();
    rec.recordNoteOn(60, 1000);
    rec.recordNoteOn(62, 1500); // +1 beat -> beat 1
    rec.recordNoteOn(64, 12000); // 10.5s pause! Should advance cleanly by <= 2 beats (not 17 beats!)
    rec.recordNoteOn(65, 12500);

    const song = rec.toSheetSong();
    expect(song.notes).toHaveLength(4);
    expect(song.notes[2].beat).toBeLessThanOrEqual(4);
    expect(song.notes[2].beat).toBeGreaterThan(song.notes[1].beat);
  });

  it('grows cleanly page after page as a kid plays dozens of notes', () => {
    const rec = new FreePlayBookRecorder();
    const scale = [60, 62, 64, 65, 67, 69, 71, 72];
    let t = 1000;
    for (let i = 0; i < 48; i++) {
      rec.recordNoteOn(scale[i % scale.length], t);
      rec.recordNoteOff(scale[i % scale.length], t + 320);
      t += 480; // ~quarter notes -> 48 beats = 12 measures!
    }

    const song = rec.toSheetSong();
    expect(song.notes).toHaveLength(48);

    // Portrait iPad: 2 measures/system, 2 lines/page -> 12 measures = 6 systems = 3 full pages!
    const portraitPages = getBookPageCount(song, 2, 2);
    expect(portraitPages.totalMeasures).toBe(12);
    expect(portraitPages.totalSystems).toBe(6);
    expect(portraitPages.totalPages).toBe(3);

    // Landscape iPad: 4 measures/system, 2 lines/page -> 12 measures = 3 systems = 2 pages!
    const landscapePages = getBookPageCount(song, 4, 2);
    expect(landscapePages.totalSystems).toBe(3);
    expect(landscapePages.totalPages).toBe(2);
  });

  it('upgrades held note durations on noteOff and respects measure boundaries', () => {
    const rec = new FreePlayBookRecorder();
    rec.recordNoteOn(60, 1000); // beat 0 of measure 1
    const upgraded = rec.recordNoteOff(60, 2900); // held 1.9s -> whole note (4 beats)
    expect(upgraded).toBe(true);
    expect(rec.toSheetSong().notes[0].durationBeats).toBe(4);

    // Note on beat 3 of a measure capped at 1 beat so it never overflows the barline
    const rec2 = new FreePlayBookRecorder();
    rec2.recordNoteOn(60, 1000); // beat 0
    rec2.recordNoteOn(62, 1500); // beat 1
    rec2.recordNoteOn(64, 2000); // beat 2
    rec2.recordNoteOn(65, 2500); // beat 3
    rec2.recordNoteOff(65, 4500); // held 2s, but only 1 beat remains in measure 1
    expect(rec2.toSheetSong().notes[3].durationBeats).toBe(1);
  });

  it('supports undoLastChord, clear, and loading a saved song to keep adding pages', () => {
    const rec = new FreePlayBookRecorder();
    rec.recordNoteOn(60, 1000);
    rec.recordNoteOn(64, 1500);
    rec.recordNoteOn(67, 1520); // chord with E4 at beat 1

    expect(rec.getNoteCount()).toBe(3);
    expect(rec.undoLastChord()).toBe(true);
    expect(rec.getNoteCount()).toBe(1); // both E4 & G4 undone together

    const saved = rec.toSheetSong({ id: 'book-1', title: 'My Song #1' });
    rec.clear();
    expect(rec.getNoteCount()).toBe(0);

    rec.loadFromSong(saved);
    expect(rec.getNoteCount()).toBe(1);
    rec.recordNoteOn(72, 5000); // add new note after loading!
    const extended = rec.toSheetSong();
    expect(extended.notes).toHaveLength(2);
    expect(extended.notes[1].beat).toBeGreaterThan(extended.notes[0].beat);
  });

  it('builds a chronological replay schedule and round-trips saved Music Book JSON cleanly', () => {
    const rec = new FreePlayBookRecorder({ title: 'Dinosaur Stomp' });
    rec.recordNoteOn(48, 1000);
    rec.recordNoteOn(60, 1015);
    rec.recordNoteOn(67, 1500);
    const song = rec.toSheetSong({ id: 'book-dino', title: 'Dinosaur Stomp' });

    const schedule = buildReplaySchedule(song, 120);
    expect(schedule).toHaveLength(3);
    expect(schedule[0].startMs).toBe(0);
    expect(schedule[1].startMs).toBe(0);
    expect(schedule[2].startMs).toBeGreaterThan(0);

    const raw = serializeBookSongs([song]);
    const loaded = parseBookSongs(raw);
    expect(loaded).toHaveLength(1);
    expect(loaded[0].title).toBe('Dinosaur Stomp');
    expect(loaded[0].difficulty).toBe('My Book');
    expect(loaded[0].isCustom).toBe(true);
    expect(loaded[0].notes).toHaveLength(3);

    expect(nextBookSongTitle(loaded)).toBe('My Song #1');
    expect(
      nextBookSongTitle([{ ...song, title: 'My Song #1' }, { ...song, title: 'My Song #2' }]),
    ).toBe('My Song #3');
  });
});
