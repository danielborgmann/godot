#pragma once

#include "core/object/ref_counted.h"
#include "core/variant/variant.h"

class AudioAnalyzer : public RefCounted {
	GDCLASS(AudioAnalyzer, RefCounted);

	// ─── Analysis Parameters ────────────────────────────────────────
	static constexpr int FFT_SIZE = 1024;
	static constexpr int HOP_SIZE = 128;
	static constexpr int HALF_FFT = FFT_SIZE / 2;

	// Frequency band bin ranges (recalculated from actual sample rate)
	int band_low_end = 7;  // ~300 Hz at 44100
	int band_mid_end = 93; // ~4000 Hz at 44100

	// Onset detection parameters (from GunJam BeatmapData.cpp)
	static constexpr float ONSET_BIN_DURATION = 0.010f;     // 10ms bins
	static constexpr float LOW_DOMINANCE_RADIUS = 0.120f;   // 120ms
	static constexpr float MID_DOMINANCE_RADIUS = 0.100f;   // 100ms
	static constexpr float HIGH_DOMINANCE_RADIUS = 0.080f;  // 80ms
	static constexpr float FULL_DOMINANCE_RADIUS = 0.120f;  // 120ms
	static constexpr float GLOBAL_FLOOR_RATIO = 0.10f;      // 10% of band peak

	// Anchor beat parameters (from GunJam SBeatmapWaveform.cpp)
	static constexpr float ANCHOR_BACKWARD_TOLERANCE = 0.035f; // 35ms
	static constexpr float ANCHOR_FORWARD_TOLERANCE = 0.015f;  // 15ms
	static constexpr float ANCHOR_MIN_CONFIDENCE = 0.15f;

	// BPM search range
	static constexpr float BPM_MIN = 60.0f;
	static constexpr float BPM_MAX = 200.0f;

	// ─── Source Info ────────────────────────────────────────────────
	int _sample_rate = 0;
	int _num_frames = 0; // number of analysis frames

	// ─── Analysis Results ──────────────────────────────────────────
	Vector<float> _waveform;       // peak amplitude per frame
	Vector<float> _onsets_low;     // onset strength per frame (raw spectral flux)
	Vector<float> _onsets_mid;
	Vector<float> _onsets_high;
	Vector<float> _onsets_full;
	Vector<float> _anchor_beat_times; // times in seconds
	float _bpm = 0.0f;
	float _bpm_phase = 0.0f; // seconds

	// ─── Onset Peak Data (intermediate) ────────────────────────────
	struct OnsetPeak {
		int frame;
		float time;
		float salience;
	};
	Vector<OnsetPeak> _peaks_low;
	Vector<OnsetPeak> _peaks_full;

	// ─── FFT Window ────────────────────────────────────────────────
	Vector<float> _window;
	void _build_window();

	// ─── Internal Methods ──────────────────────────────────────────
	void _decode_mp3(const String &p_path, Vector<float> &r_mono_samples);
	void _run_spectral_analysis(const Vector<float> &p_mono);
	void _detect_onset_peaks(const Vector<float> &p_flux, float p_dominance_radius, float p_frame_duration, Vector<OnsetPeak> &r_peaks);
	void _find_anchor_beats();
	void _estimate_bpm();

	// Cache format
	static constexpr uint32_t CACHE_MAGIC = 0x52414E41; // "RANA"
	static constexpr uint32_t CACHE_VERSION = 2;

protected:
	static void _bind_methods();

public:
	void analyze(const String &p_path);

	PackedFloat32Array get_waveform() const;
	PackedFloat32Array get_onsets_low() const;
	PackedFloat32Array get_onsets_mid() const;
	PackedFloat32Array get_onsets_high() const;
	PackedFloat32Array get_onsets_full() const;
	PackedFloat32Array get_anchor_beats() const;

	float get_bpm() const;
	float get_bpm_phase() const;
	int get_sample_rate() const;
	int get_frame_count() const;
	float get_frame_time(int p_frame_index) const;

	Error save_cache(const String &p_path);
	Error load_cache(const String &p_path);

	AudioAnalyzer();
};
