#include "audio_analyzer.h"

#include "core/io/file_access.h"
#include "core/math/math_funcs.h"
#include "core/os/memory.h"

#include <cmath>
#include <cstring>

// dr_mp3 — declarations only. Implementation is compiled in modules/mp3/.
#define DR_MP3_FLOAT_OUTPUT
#define DR_MP3_NO_STDIO
#include "thirdparty/dr_libs/dr_bridge.h"
#include "thirdparty/dr_libs/dr_mp3.h"

// ─── smbFft ─────────────────────────────────────────────────────────────────
// Copied from servers/audio/effects/audio_effect_spectrum_analyzer.cpp
// (C)1996 S.M.Bernsee. Sign = -1 is FFT, 1 is iFFT.
// fftBuffer is interleaved complex: [re0, im0, re1, im1, ...], length 2*fftFrameSize.

static void smbFft(float *fftBuffer, long fftFrameSize, long sign) {
	float wr, wi, arg, *p1, *p2, temp;
	float tr, ti, ur, ui, *p1r, *p1i, *p2r, *p2i;
	long i, bitm, j, le, le2, k;

	for (i = 2; i < 2 * fftFrameSize - 2; i += 2) {
		for (bitm = 2, j = 0; bitm < 2 * fftFrameSize; bitm <<= 1) {
			if (i & bitm) {
				j++;
			}
			j <<= 1;
		}
		if (i < j) {
			p1 = fftBuffer + i;
			p2 = fftBuffer + j;
			temp = *p1;
			*(p1++) = *p2;
			*(p2++) = temp;
			temp = *p1;
			*p1 = *p2;
			*p2 = temp;
		}
	}
	for (k = 0, le = 2; k < (long)(std::log((double)fftFrameSize) / std::log(2.) + .5); k++) {
		le <<= 1;
		le2 = le >> 1;
		ur = 1.0;
		ui = 0.0;
		arg = Math::PI / (le2 >> 1);
		wr = std::cos(arg);
		wi = sign * std::sin(arg);
		for (j = 0; j < le2; j += 2) {
			p1r = fftBuffer + j;
			p1i = p1r + 1;
			p2r = p1r + le2;
			p2i = p2r + 1;
			for (i = j; i < 2 * fftFrameSize; i += le) {
				tr = *p2r * ur - *p2i * ui;
				ti = *p2r * ui + *p2i * ur;
				*p2r = *p1r - tr;
				*p2i = *p1i - ti;
				*p1r += tr;
				*p1i += ti;
				p1r += le;
				p1i += le;
				p2r += le;
				p2i += le;
			}
			tr = ur * wr - ui * wi;
			ui = ur * wi + ui * wr;
			ur = tr;
		}
	}
}

// ─── Constructor ────────────────────────────────────────────────────────────

AudioAnalyzer::AudioAnalyzer() {
	_build_window();
}

// ─── Blackman-Harris Window ─────────────────────────────────────────────────

void AudioAnalyzer::_build_window() {
	_window.resize(FFT_SIZE);
	float *w = _window.ptrw();
	for (int i = 0; i < FFT_SIZE; i++) {
		float t = (float)i / (float)(FFT_SIZE - 1);
		// Blackman-Harris 4-term
		w[i] = 0.35875f - 0.48829f * std::cos(2.0f * Math::PI * t) + 0.14128f * std::cos(4.0f * Math::PI * t) - 0.01168f * std::cos(6.0f * Math::PI * t);
	}
}

// ─── MP3 Decode ─────────────────────────────────────────────────────────────

void AudioAnalyzer::_decode_mp3(const String &p_path, Vector<float> &r_mono_samples) {
	// Load file bytes through Godot's file system
	Ref<FileAccess> f = FileAccess::open(p_path, FileAccess::READ);
	ERR_FAIL_COND_MSG(f.is_null(), "AudioAnalyzer: Cannot open file: " + p_path);

	uint64_t file_len = f->get_length();
	Vector<uint8_t> file_data;
	file_data.resize(file_len);
	f->get_buffer(file_data.ptrw(), file_len);
	f.unref();

	// Decode with dr_mp3
	drmp3 mp3d;
	int success = drmp3_init_memory(&mp3d, file_data.ptr(), file_len, (drmp3_allocation_callbacks *)&dr_alloc_calls);
	ERR_FAIL_COND_MSG(!success || mp3d.sampleRate == 0, "AudioAnalyzer: Failed to decode MP3: " + p_path);

	_sample_rate = mp3d.sampleRate;
	int channels = mp3d.channels;

	drmp3_uint64 total_pcm_frames = drmp3_get_pcm_frame_count(&mp3d);

	// Read all frames as interleaved float
	Vector<float> interleaved;
	interleaved.resize(total_pcm_frames * channels);
	drmp3_uint64 frames_read = drmp3_read_pcm_frames_f32(&mp3d, total_pcm_frames, interleaved.ptrw());
	drmp3_uninit(&mp3d);

	// Mixdown to mono
	r_mono_samples.resize(frames_read);
	float *mono = r_mono_samples.ptrw();
	const float *src = interleaved.ptr();

	if (channels == 1) {
		memcpy(mono, src, frames_read * sizeof(float));
	} else {
		float inv_ch = 1.0f / (float)channels;
		for (uint64_t i = 0; i < frames_read; i++) {
			float sum = 0.0f;
			for (int c = 0; c < channels; c++) {
				sum += src[i * channels + c];
			}
			mono[i] = sum * inv_ch;
		}
	}

	// Recalculate band boundaries for actual sample rate
	float bin_width = (float)_sample_rate / (float)FFT_SIZE;
	band_low_end = (int)std::ceil(300.0f / bin_width);
	band_mid_end = (int)std::ceil(4000.0f / bin_width);
	if (band_low_end < 1) {
		band_low_end = 1;
	}
	if (band_mid_end > HALF_FFT) {
		band_mid_end = HALF_FFT;
	}
}

// ─── Spectral Analysis (FFT sweep + flux) ───────────────────────────────────

void AudioAnalyzer::_run_spectral_analysis(const Vector<float> &p_mono) {
	int num_samples = p_mono.size();
	if (num_samples < FFT_SIZE) {
		_num_frames = 0;
		return;
	}

	_num_frames = (num_samples - FFT_SIZE) / HOP_SIZE + 1;
	const float *mono = p_mono.ptr();
	const float *win = _window.ptr();

	_waveform.resize(_num_frames);
	_onsets_low.resize(_num_frames);
	_onsets_mid.resize(_num_frames);
	_onsets_high.resize(_num_frames);
	_onsets_full.resize(_num_frames);

	// Zero the onset arrays (first frame has no previous)
	memset(_onsets_low.ptrw(), 0, _num_frames * sizeof(float));
	memset(_onsets_mid.ptrw(), 0, _num_frames * sizeof(float));
	memset(_onsets_high.ptrw(), 0, _num_frames * sizeof(float));
	memset(_onsets_full.ptrw(), 0, _num_frames * sizeof(float));

	// FFT buffer: interleaved complex [re, im, re, im, ...]
	Vector<float> fft_buf;
	fft_buf.resize(FFT_SIZE * 2);

	// Current and previous magnitude spectra
	Vector<float> mag_curr;
	mag_curr.resize(HALF_FFT);
	Vector<float> mag_prev;
	mag_prev.resize(HALF_FFT);
	memset(mag_prev.ptrw(), 0, HALF_FFT * sizeof(float));

	float *wave_w = _waveform.ptrw();
	float *onset_low_w = _onsets_low.ptrw();
	float *onset_mid_w = _onsets_mid.ptrw();
	float *onset_high_w = _onsets_high.ptrw();
	float *onset_full_w = _onsets_full.ptrw();

	for (int frame = 0; frame < _num_frames; frame++) {
		int offset = frame * HOP_SIZE;

		// Compute peak amplitude for waveform display (over the hop window)
		float peak = 0.0f;
		int hop_end = MIN(offset + HOP_SIZE, num_samples);
		for (int i = offset; i < hop_end; i++) {
			float a = std::fabs(mono[i]);
			if (a > peak) {
				peak = a;
			}
		}
		wave_w[frame] = peak;

		// Apply window and pack into interleaved complex format
		float *fft = fft_buf.ptrw();
		for (int i = 0; i < FFT_SIZE; i++) {
			int si = offset + i;
			float sample = (si < num_samples) ? mono[si] : 0.0f;
			fft[i * 2] = sample * win[i];     // real
			fft[i * 2 + 1] = 0.0f;            // imaginary
		}

		// FFT
		smbFft(fft, FFT_SIZE, -1);

		// Extract magnitudes
		float *mag = mag_curr.ptrw();
		for (int i = 0; i < HALF_FFT; i++) {
			float re = fft[i * 2];
			float im = fft[i * 2 + 1];
			mag[i] = std::sqrt(re * re + im * im);
		}

		// Spectral flux (half-wave rectified) per band
		if (frame > 0) {
			const float *prev = mag_prev.ptr();

			float flux_low = 0.0f;
			for (int i = 0; i < band_low_end; i++) {
				float diff = mag[i] - prev[i];
				if (diff > 0.0f) {
					flux_low += diff;
				}
			}
			onset_low_w[frame] = flux_low;

			float flux_mid = 0.0f;
			for (int i = band_low_end; i < band_mid_end; i++) {
				float diff = mag[i] - prev[i];
				if (diff > 0.0f) {
					flux_mid += diff;
				}
			}
			onset_mid_w[frame] = flux_mid;

			float flux_high = 0.0f;
			for (int i = band_mid_end; i < HALF_FFT; i++) {
				float diff = mag[i] - prev[i];
				if (diff > 0.0f) {
					flux_high += diff;
				}
			}
			onset_high_w[frame] = flux_high;

			float flux_full = 0.0f;
			for (int i = 0; i < HALF_FFT; i++) {
				float diff = mag[i] - prev[i];
				if (diff > 0.0f) {
					flux_full += diff;
				}
			}
			onset_full_w[frame] = flux_full;
		}

		// Swap current/previous magnitudes
		float *tmp = mag_prev.ptrw();
		memcpy(tmp, mag, HALF_FFT * sizeof(float));
	}
}

// ─── Onset Peak Detection ───────────────────────────────────────────────────

void AudioAnalyzer::_detect_onset_peaks(const Vector<float> &p_flux, float p_dominance_radius, float p_frame_duration, Vector<OnsetPeak> &r_peaks) {
	r_peaks.clear();
	int num = p_flux.size();
	if (num == 0) {
		return;
	}

	const float *flux = p_flux.ptr();

	// Step 1: Downsample into 10ms bins (max within bin)
	int bin_size = MAX(1, (int)(ONSET_BIN_DURATION / p_frame_duration));
	int num_bins = (num + bin_size - 1) / bin_size;

	Vector<float> bins;
	bins.resize(num_bins);
	Vector<int> bin_source_frame; // which original frame had the max
	bin_source_frame.resize(num_bins);

	float *bin_w = bins.ptrw();
	int *bsf_w = bin_source_frame.ptrw();

	for (int b = 0; b < num_bins; b++) {
		int start = b * bin_size;
		int end = MIN(start + bin_size, num);
		float max_val = 0.0f;
		int max_frame = start;
		for (int i = start; i < end; i++) {
			if (flux[i] > max_val) {
				max_val = flux[i];
				max_frame = i;
			}
		}
		bin_w[b] = max_val;
		bsf_w[b] = max_frame;
	}

	// Step 2: Find global peak for floor threshold
	float band_peak = 0.0f;
	for (int b = 0; b < num_bins; b++) {
		if (bin_w[b] > band_peak) {
			band_peak = bin_w[b];
		}
	}
	float global_floor = band_peak * GLOBAL_FLOOR_RATIO;

	// Step 3: Find local maxima using dominance radius
	float bin_duration = bin_size * p_frame_duration;
	int dom_bins = MAX(1, (int)(p_dominance_radius / bin_duration));

	for (int b = 0; b < num_bins; b++) {
		if (bin_w[b] < global_floor) {
			continue;
		}

		// Check if this bin dominates within ±dom_bins
		bool dominant = true;
		int range_start = MAX(0, b - dom_bins);
		int range_end = MIN(num_bins - 1, b + dom_bins);
		for (int j = range_start; j <= range_end; j++) {
			if (j != b && bin_w[j] > bin_w[b]) {
				dominant = false;
				break;
			}
		}

		if (dominant) {
			OnsetPeak peak;
			peak.frame = bsf_w[b];
			peak.time = peak.frame * p_frame_duration;
			peak.salience = bin_w[b] / band_peak;
			r_peaks.push_back(peak);
		}
	}
}

// ─── Anchor Beats ───────────────────────────────────────────────────────────

void AudioAnalyzer::_find_anchor_beats() {
	_anchor_beat_times.clear();

	for (int i = 0; i < _peaks_low.size(); i++) {
		const OnsetPeak &low = _peaks_low[i];

		// Find nearest full-band peak within asymmetric tolerance window
		// Full peak may be up to 35ms BEFORE or 15ms AFTER the low peak
		float best_confidence = 0.0f;

		for (int j = 0; j < _peaks_full.size(); j++) {
			const OnsetPeak &full = _peaks_full[j];
			float dt = full.time - low.time; // positive = full is after low

			if (dt < -ANCHOR_BACKWARD_TOLERANCE || dt > ANCHOR_FORWARD_TOLERANCE) {
				continue;
			}

			float confidence = low.salience * full.salience;
			if (confidence > best_confidence) {
				best_confidence = confidence;
			}
		}

		if (best_confidence >= ANCHOR_MIN_CONFIDENCE) {
			// Anchor position is the LOW peak time
			_anchor_beat_times.push_back(low.time);
		}
	}
}

// ─── BPM Estimation ─────────────────────────────────────────────────────────

void AudioAnalyzer::_estimate_bpm() {
	_bpm = 0.0f;
	_bpm_phase = 0.0f;

	if (_anchor_beat_times.size() < 4 || _num_frames < 2) {
		return;
	}

	float frame_duration = (float)HOP_SIZE / (float)_sample_rate;
	float total_duration = _num_frames * frame_duration;

	// Build binary onset array (one entry per analysis frame)
	Vector<bool> onset_grid;
	onset_grid.resize(_num_frames);
	for (int i = 0; i < _num_frames; i++) {
		onset_grid.write[i] = false;
	}

	for (int i = 0; i < _anchor_beat_times.size(); i++) {
		int frame = (int)(_anchor_beat_times[i] / frame_duration);
		if (frame >= 0 && frame < _num_frames) {
			onset_grid.write[frame] = true;
		}
	}

	// Autocorrelation for BPM range
	float best_corr = 0.0f;
	int best_lag = 0;

	int min_lag = (int)(60.0f / BPM_MAX / frame_duration); // fastest BPM = shortest lag
	int max_lag = (int)(60.0f / BPM_MIN / frame_duration); // slowest BPM = longest lag
	min_lag = MAX(1, min_lag);
	max_lag = MIN(max_lag, _num_frames / 2);

	for (int lag = min_lag; lag <= max_lag; lag++) {
		float corr = 0.0f;
		int count = 0;
		for (int i = 0; i < _num_frames - lag; i++) {
			if (onset_grid[i] && onset_grid[i + lag]) {
				corr += 1.0f;
			}
			count++;
		}
		if (count > 0) {
			corr /= (float)count;
		}

		if (corr > best_corr) {
			best_corr = corr;
			best_lag = lag;
		}
	}

	if (best_lag == 0) {
		return;
	}

	// Octave correction: autocorrelation often finds half-time (e.g., 62.5 instead of 125).
	// Check if the correlation at half-lag (double BPM) is at least 80% as strong.
	// If so, prefer the faster tempo — it's more likely the perceived beat.
	int half_lag = best_lag / 2;
	if (half_lag >= min_lag) {
		// Recompute correlation at half_lag
		float half_corr = 0.0f;
		int half_count = 0;
		for (int i = 0; i < _num_frames - half_lag; i++) {
			if (onset_grid[i] && onset_grid[i + half_lag]) {
				half_corr += 1.0f;
			}
			half_count++;
		}
		if (half_count > 0) {
			half_corr /= (float)half_count;
		}
		if (half_corr >= best_corr * 0.8f) {
			best_lag = half_lag;
			best_corr = half_corr;
		}
	}

	_bpm = 60.0f / (best_lag * frame_duration);

	// Octave folding: keep BPM in a perceptually useful range (80–180).
	// 62.5 BPM electropop is perceived as 125; 200+ is usually double-time.
	while (_bpm < 80.0f) {
		_bpm *= 2.0f;
	}
	while (_bpm > 180.0f) {
		_bpm /= 2.0f;
	}

	// Phase alignment (ported from GunJam GenerateBeatStructure).
	// For each possible phase offset within one beat period, sum onset energy
	// at every beat position across the song. The phase with the highest
	// total energy is where beats actually land.
	//
	// CRITICAL: Use low-band onset frames (kick drum energy), not total
	// spectral flux. Total flux can't distinguish beats from off-beats
	// because hi-hats and rhythm guitar create equal energy on both.
	// Kicks define where the beat actually is.
	int beat_period_frames = (int)(60.0f / _bpm / frame_duration);

	const bool has_low_band = (_onsets_low.size() == _num_frames);
	const Vector<float> &phase_frames = has_low_band ? _onsets_low : _onsets_full;

	if (beat_period_frames > 0 && (int)phase_frames.size() > beat_period_frames * 4) {
		// Small window around each beat position to catch slightly off-grid transients.
		int sum_half_width = MAX(1, beat_period_frames / 16);

		float best_energy = -1.0f;
		int best_phase = 0;

		for (int phase = 0; phase < beat_period_frames; phase++) {
			float energy = 0.0f;

			for (int beat_frame = phase; beat_frame < (int)phase_frames.size(); beat_frame += beat_period_frames) {
				for (int w = -sum_half_width; w <= sum_half_width; w++) {
					int f = beat_frame + w;
					if (f >= 0 && f < (int)phase_frames.size()) {
						energy += phase_frames[f];
					}
				}
			}

			if (energy > best_energy) {
				best_energy = energy;
				best_phase = phase;
			}
		}

		_bpm_phase = best_phase * frame_duration;

		print_line(vformat("Phase-aligned beat detection: offset=%.1fms (phase=%d/%d frames, band=%s)",
			_bpm_phase * 1000.0f, best_phase, beat_period_frames,
			has_low_band ? "low" : "total"));
	}
}

// ─── Main Analyze ───────────────────────────────────────────────────────────

void AudioAnalyzer::analyze(const String &p_path) {
	// Reset
	_waveform.clear();
	_onsets_low.clear();
	_onsets_mid.clear();
	_onsets_high.clear();
	_onsets_full.clear();
	_anchor_beat_times.clear();
	_peaks_low.clear();
	_peaks_full.clear();
	_bpm = 0.0f;
	_bpm_phase = 0.0f;
	_num_frames = 0;
	_sample_rate = 0;

	// Step 1: Decode MP3 to mono PCM
	Vector<float> mono;
	_decode_mp3(p_path, mono);
	if (mono.size() == 0 || _sample_rate == 0) {
		return;
	}

	// Step 2: FFT sweep → waveform + spectral flux
	_run_spectral_analysis(mono);
	if (_num_frames == 0) {
		return;
	}

	// Step 3: Onset peak detection for each band
	float frame_duration = (float)HOP_SIZE / (float)_sample_rate;

	Vector<OnsetPeak> peaks_mid, peaks_high;
	_detect_onset_peaks(_onsets_low, LOW_DOMINANCE_RADIUS, frame_duration, _peaks_low);
	_detect_onset_peaks(_onsets_mid, MID_DOMINANCE_RADIUS, frame_duration, peaks_mid);
	_detect_onset_peaks(_onsets_high, HIGH_DOMINANCE_RADIUS, frame_duration, peaks_high);
	_detect_onset_peaks(_onsets_full, FULL_DOMINANCE_RADIUS, frame_duration, _peaks_full);

	// Step 4: Anchor beats
	_find_anchor_beats();

	// Step 5: BPM estimation
	_estimate_bpm();
}

// ─── Accessors ──────────────────────────────────────────────────────────────

static PackedFloat32Array _vec_to_packed(const Vector<float> &v) {
	PackedFloat32Array arr;
	arr.resize(v.size());
	if (v.size() > 0) {
		memcpy(arr.ptrw(), v.ptr(), v.size() * sizeof(float));
	}
	return arr;
}

PackedFloat32Array AudioAnalyzer::get_waveform() const { return _vec_to_packed(_waveform); }
PackedFloat32Array AudioAnalyzer::get_onsets_low() const { return _vec_to_packed(_onsets_low); }
PackedFloat32Array AudioAnalyzer::get_onsets_mid() const { return _vec_to_packed(_onsets_mid); }
PackedFloat32Array AudioAnalyzer::get_onsets_high() const { return _vec_to_packed(_onsets_high); }
PackedFloat32Array AudioAnalyzer::get_onsets_full() const { return _vec_to_packed(_onsets_full); }
PackedFloat32Array AudioAnalyzer::get_anchor_beats() const { return _vec_to_packed(_anchor_beat_times); }

float AudioAnalyzer::get_bpm() const { return _bpm; }
float AudioAnalyzer::get_bpm_phase() const { return _bpm_phase; }
int AudioAnalyzer::get_sample_rate() const { return _sample_rate; }
int AudioAnalyzer::get_frame_count() const { return _num_frames; }

float AudioAnalyzer::get_frame_time(int p_frame_index) const {
	if (_sample_rate == 0) {
		return 0.0f;
	}
	return (float)(p_frame_index * HOP_SIZE) / (float)_sample_rate;
}

// ─── Binary Cache ───────────────────────────────────────────────────────────

Error AudioAnalyzer::save_cache(const String &p_path) {
	Ref<FileAccess> f = FileAccess::open(p_path, FileAccess::WRITE);
	ERR_FAIL_COND_V_MSG(f.is_null(), ERR_FILE_CANT_OPEN, "AudioAnalyzer: Cannot write cache: " + p_path);

	f->store_32(CACHE_MAGIC);
	f->store_32(CACHE_VERSION);
	f->store_32((uint32_t)_sample_rate);
	f->store_32((uint32_t)_num_frames);
	f->store_32((uint32_t)_anchor_beat_times.size());
	f->store_float(_bpm);
	f->store_float(_bpm_phase);

	// Store arrays as raw buffers
	if (_num_frames > 0) {
		f->store_buffer((const uint8_t *)_waveform.ptr(), _num_frames * sizeof(float));
		f->store_buffer((const uint8_t *)_onsets_low.ptr(), _num_frames * sizeof(float));
		f->store_buffer((const uint8_t *)_onsets_mid.ptr(), _num_frames * sizeof(float));
		f->store_buffer((const uint8_t *)_onsets_high.ptr(), _num_frames * sizeof(float));
		f->store_buffer((const uint8_t *)_onsets_full.ptr(), _num_frames * sizeof(float));
	}

	if (_anchor_beat_times.size() > 0) {
		f->store_buffer((const uint8_t *)_anchor_beat_times.ptr(), _anchor_beat_times.size() * sizeof(float));
	}

	return OK;
}

Error AudioAnalyzer::load_cache(const String &p_path) {
	Ref<FileAccess> f = FileAccess::open(p_path, FileAccess::READ);
	ERR_FAIL_COND_V_MSG(f.is_null(), ERR_FILE_CANT_OPEN, "AudioAnalyzer: Cannot read cache: " + p_path);

	uint32_t magic = f->get_32();
	ERR_FAIL_COND_V_MSG(magic != CACHE_MAGIC, ERR_FILE_UNRECOGNIZED, "AudioAnalyzer: Invalid cache magic");

	uint32_t version = f->get_32();
	ERR_FAIL_COND_V_MSG(version != CACHE_VERSION, ERR_FILE_UNRECOGNIZED, "AudioAnalyzer: Unsupported cache version");

	_sample_rate = (int)f->get_32();
	_num_frames = (int)f->get_32();
	int num_anchors = (int)f->get_32();
	_bpm = f->get_float();
	_bpm_phase = f->get_float();

	auto read_float_array = [&](Vector<float> &arr, int count) {
		arr.resize(count);
		if (count > 0) {
			f->get_buffer((uint8_t *)arr.ptrw(), count * sizeof(float));
		}
	};

	read_float_array(_waveform, _num_frames);
	read_float_array(_onsets_low, _num_frames);
	read_float_array(_onsets_mid, _num_frames);
	read_float_array(_onsets_high, _num_frames);
	read_float_array(_onsets_full, _num_frames);
	read_float_array(_anchor_beat_times, num_anchors);

	return OK;
}

// ─── Bind Methods ───────────────────────────────────────────────────────────

void AudioAnalyzer::_bind_methods() {
	ClassDB::bind_method(D_METHOD("analyze", "path"), &AudioAnalyzer::analyze);

	ClassDB::bind_method(D_METHOD("get_waveform"), &AudioAnalyzer::get_waveform);
	ClassDB::bind_method(D_METHOD("get_onsets_low"), &AudioAnalyzer::get_onsets_low);
	ClassDB::bind_method(D_METHOD("get_onsets_mid"), &AudioAnalyzer::get_onsets_mid);
	ClassDB::bind_method(D_METHOD("get_onsets_high"), &AudioAnalyzer::get_onsets_high);
	ClassDB::bind_method(D_METHOD("get_onsets_full"), &AudioAnalyzer::get_onsets_full);
	ClassDB::bind_method(D_METHOD("get_anchor_beats"), &AudioAnalyzer::get_anchor_beats);

	ClassDB::bind_method(D_METHOD("get_bpm"), &AudioAnalyzer::get_bpm);
	ClassDB::bind_method(D_METHOD("get_bpm_phase"), &AudioAnalyzer::get_bpm_phase);
	ClassDB::bind_method(D_METHOD("get_sample_rate"), &AudioAnalyzer::get_sample_rate);
	ClassDB::bind_method(D_METHOD("get_frame_count"), &AudioAnalyzer::get_frame_count);
	ClassDB::bind_method(D_METHOD("get_frame_time", "frame_index"), &AudioAnalyzer::get_frame_time);

	ClassDB::bind_method(D_METHOD("save_cache", "path"), &AudioAnalyzer::save_cache);
	ClassDB::bind_method(D_METHOD("load_cache", "path"), &AudioAnalyzer::load_cache);
}
