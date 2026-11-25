"""Extract spectral features from epoched resting-state EEG.

For each diagnostic group and eyes condition, the Welch power spectral density is
computed per epoch and averaged across epochs. From the averaged spectrum the script
derives, per channel, the relative band powers (integrated, linear and in dB), their
ratios, the peak alpha frequency (PAF) and the aperiodic 1/f intercept and exponent
(fit with FOOOF on the spectrum of per-epoch standardized data).

Inputs:  diagnosis CSV with a 'diagnosis' column (the diagnostic groups to process), and for each diagnosis
         <project_root>/<diagnosis>/<EC|EO>_epochs_<epoch_len>s[_ICA]/<subject>/<eyes>/
         containing <subject>_<eyes>_epo.fif and <subject>_metadata.csv (from epoching.py).
Outputs: <epochs folder>/features/psd_<window>s_welch/PSD_avg_<eyes>.csv (linear)
         and PSD_avgdB_<eyes>.csv (dB), one row per subject.

Usage:
    python psd_features.py --counts diagnosis_counts.csv --project_root /path/to/project \
        [--epoch_len 8] [--ica]
"""

import argparse
import os

import mne
import numpy as np
import pandas as pd
from fooof import FOOOF

WINDOW_SEC = 2
OVERLAP_FRAC = 0.5
FMIN = 0.5
FMAX = 50
N_JOBS = -1

BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 8),
    'alpha': (8, 12),
    'beta': (12, 30),
    'gamma': (30, 50),
    'theta1': (4, 6),
    'theta2': (6, 8),
    'alpha1': (8.5, 10.5),
    'alpha2': (10.5, 12.5),
    'beta1': (12.5, 18.5),
    'beta2': (18.5, 21),
    'beta3': (21, 30),
    'gamma1': (30, 40),
    'gamma2': (40, 50),
}


def get_subject_info(ep, subj, eyes, origin, epoch_len):
    """Subject demographics and recording information from the metadata written by epoching.py."""
    metadata = pd.read_csv(os.path.join(origin, subj, f'{eyes.lower()}', f"{subj}_metadata.csv"))
    n_channels = len(ep.ch_names)

    sex = "Unknown"
    age = "Unknown"
    site = "Unknown"
    rs_time = "Unknown"

    if metadata is not None:
        if 'sex' in metadata.columns:
            sex = metadata['sex'].iloc[0]
        if 'age' in metadata.columns:
            age = metadata['age'].iloc[0]
        if 'site' in metadata.columns:
            site = metadata['site'].iloc[0]
        if 'rs_time' in metadata.columns:
            rs_time = metadata['rs_time'].iloc[0]
        montage = metadata['placement_scheme'].iloc[0] if 'placement_scheme' in metadata.columns else 'Unknown'

    return {
        'montage': montage,
        'n_channels': n_channels,
        'sex': sex,
        'age': age,
        'site': site,
        'rs_time': rs_time,
        'epoch_len': epoch_len
    }


def compute_power_ratios(features_df, bands, channels=None):
    """
    Compute power ratios for each channel from a DataFrame of per-band spectral power features.
    Assumes features are named like "{band}_{channel}" with bands: delta, theta, alpha, beta, gamma.
    Creates new columns with names such as "theta_delta_ratio_{channel}".
    """
    df = features_df.copy()
    band_names = list(bands.keys())

    if not channels:
        channels = set()
        for col in df.columns:
            parts = col.split('_', 1)
            if len(parts) == 2 and parts[0] in bands:
                channels.add(parts[1])
        channels = sorted(channels)

    # Each ratio is (numerator bands, denominator bands)
    ops = {
        "theta_delta_ratio": (["theta"], ["delta"]),
        "theta_beta_ratio": (["theta"], ["beta"]),
        "theta_alpha_ratio": (["theta"], ["alpha"]),
        "alpha_beta_ratio": (["alpha"], ["beta"]),
        "beta_delta_ratio": (["beta"], ["delta"]),
        "gamma_beta_ratio": (["gamma"], ["beta"]),
        "thetaalpha_beta_ratio": (["theta", "alpha"], ["beta"]),
        "fast_slow_ratio": (["beta", "alpha"], ["delta", "theta"]),
    }

    new_cols = {}
    for ch in channels:
        band_cols = {b: f"{b}_{ch}" for b in band_names}

        for ratio_name, (num_bands, den_bands) in ops.items():
            required = [band_cols[b] for b in num_bands + den_bands]
            if all(col in df.columns for col in required):
                num = sum(df[band_cols[b]] for b in num_bands)
                den = sum(df[band_cols[b]] for b in den_bands)
                new_cols[f"{ratio_name}_{ch}"] = num / den

    if not new_cols:
        return df

    ratios_df = pd.DataFrame(new_cols, index=df.index)
    result = pd.concat([df, ratios_df], axis=1)
    return result


def standardize_epochs(epochs):
    """Z-score each epoch/channel independently. Returns a new Epochs object."""
    epochs_std = epochs.copy()
    data = epochs_std.get_data()
    mean = data.mean(axis=-1, keepdims=True)
    std = data.std(axis=-1, keepdims=True)
    std[std == 0] = 1
    epochs_std._data = (data - mean) / std
    return epochs_std


def compute_psd_features(epochs):
    """
    Average the Welch PSD over epochs and extract, per channel, the integrated relative power
    per band, the band ratios, PAF and the FOOOF aperiodic parameters.
    Returns the linear and dB feature DataFrames (one row each), the per-epoch PSD and the averaged PSD.
    """
    sfreq = epochs.info['sfreq']
    bands = BANDS
    ch_names = epochs.ch_names
    # 2 s window = 400 samples at 200 Hz, zero-padded to the next power of two (512)
    n_fft = 2 ** (int((WINDOW_SEC * sfreq) - 1)).bit_length()

    epochs_standard = standardize_epochs(epochs)

    psd_all = epochs.compute_psd(method='welch',
                                 window='hamming',
                                 fmin=FMIN, fmax=FMAX,
                                 n_fft=n_fft, n_overlap=int((WINDOW_SEC * sfreq) * OVERLAP_FRAC),
                                 picks='eeg', exclude='bads',
                                 n_jobs=N_JOBS,
                                 remove_dc=True,
                                 verbose=True)
    psd_all_standard = epochs_standard.compute_psd(method='welch',
                                                   window='hamming',
                                                   fmin=FMIN, fmax=FMAX,
                                                   n_fft=n_fft, n_overlap=int((WINDOW_SEC * sfreq) * OVERLAP_FRAC),
                                                   picks='eeg', exclude='bads',
                                                   n_jobs=N_JOBS,
                                                   remove_dc=True,
                                                   verbose=True)

    psd_copy = psd_all.copy()
    psd_mean = psd_copy.average(method='mean')
    avg_psd, freqs = psd_mean.get_data(return_freqs=True)

    psd_all_standard_mean = psd_all_standard.copy().average(method='mean')
    avg_psd_std_mean = psd_all_standard_mean.get_data(return_freqs=False)

    total_power = np.trapz(avg_psd, freqs, axis=1)[:, None]

    # Relative power spectrum (each channel divided by its total power) and the same in dB
    rel_psd = np.squeeze(avg_psd / total_power)
    db_psd = 10 * np.log10(rel_psd)

    feat_avg = {}
    dbfeat_avg = {}

    # PAF: frequency of the largest local maximum of the alpha-band PSD (derivative sign change),
    # falling back to the global maximum of the band when there is no local maximum
    alpha_min, alpha_max = BANDS['alpha']
    alpha_mask = (freqs >= alpha_min) & (freqs <= alpha_max)
    alpha_psd = avg_psd[:, alpha_mask]
    alpha_frequencies = freqs[alpha_mask]

    paf_values = [np.nan] * len(ch_names)
    if alpha_psd.size > 0:
        d = np.diff(alpha_psd, axis=1)
        s = np.sign(d)
        s_f = s.copy()
        if s_f.shape[1] > 0:
            for i in range(1, s_f.shape[1]): s_f[:, i] = np.where(s_f[:, i] == 0, s_f[:, i-1], s_f[:, i])
            for i in range(s_f.shape[1]-2, -1, -1): s_f[:, i] = np.where(s_f[:, i] == 0, s_f[:, i+1], s_f[:, i])
        max_power_index = np.array([
            (lambda inds, ch=ch: (inds[np.argmax(alpha_psd[ch, inds])] if inds.size else np.argmax(alpha_psd[ch])))
            ((np.where((s_f[ch, :-1] > 0) & (s_f[ch, 1:] < 0))[0] + 1))
            for ch in range(alpha_psd.shape[0])
        ], dtype=int)
        paf_values = alpha_frequencies[max_power_index]

    for ch_idx, ch_name in enumerate(ch_names):
        feat_avg[f"PAF_{ch_name}"] = paf_values[ch_idx]

    # Band power: integral of the relative spectrum (linear and dB) over the band
    for band, (fmin, fmax) in bands.items():
        band_mask = (freqs >= fmin) & (freqs < fmax)

        for ch_idx, ch_name in enumerate(ch_names):
            feat_avg[f"{band}_{ch_name}"] = np.trapz(rel_psd[ch_idx, band_mask], freqs[band_mask])
            dbfeat_avg[f"{band}_{ch_name}"] = np.trapz(db_psd[ch_idx, band_mask], freqs[band_mask])

    # Aperiodic fit per channel on the spectrum of the standardized epochs
    fooof_fits = {}
    freq_range = [0.5, 50]
    for ch_idx, ch_name in enumerate(ch_names):

        fmin, fmax = float(freq_range[0]), float(freq_range[1])
        mask = (freqs >= fmin) & (freqs <= fmax)
        psd_ch = avg_psd_std_mean[ch_idx, :]
        freqs_fit = freqs[mask]
        psd_fit = psd_ch[mask]

        # Minimum peak width is twice the frequency resolution
        freq_diffs = np.diff(freqs_fit)
        freq_res = float(np.median(freq_diffs))
        min_peak_width = 2.0 * freq_res + 1e-12
        max_peak_width = 8.0

        fm = FOOOF(aperiodic_mode='fixed',
                   max_n_peaks=6,
                   peak_width_limits=[min_peak_width, max_peak_width])

        fm.fit(freqs_fit, psd_fit, [fmin, fmax])
        ap = getattr(fm, 'aperiodic_params_', None)
        intercept = float(ap[0])
        exponent = float(ap[1])
        r2 = float(getattr(fm, 'r_squared_', np.nan))

        feat_avg[f"oneoverfintercept_{ch_name}"] = intercept or 0
        feat_avg[f"oneoverf_{ch_name}"] = exponent or 0
        feat_avg[f"fooof_r2_{ch_name}"] = r2
        fooof_fits[ch_idx] = r2

    print(f"FOOOF average (all ch) fit R²: {np.nanmean(list(fooof_fits.values())):.3f} and standard deviation across channels: {np.nanstd(list(fooof_fits.values())):.3f}")

    feat_avg_df = pd.DataFrame([feat_avg])
    feat_avg_df['n_epochs'] = len(epochs)
    dbfeat_avg_df = pd.DataFrame([dbfeat_avg])
    dbfeat_avg_df['n_epochs'] = len(epochs)
    feat_avg_df = compute_power_ratios(feat_avg_df, BANDS, epochs.ch_names)
    dbfeat_avg_df = compute_power_ratios(dbfeat_avg_df, BANDS, epochs.ch_names)

    return feat_avg_df, dbfeat_avg_df, psd_all, psd_mean


def process_subject_features_by_eye(epochs_dict):
    """
    Compute the features of a subject for each eyes condition in epochs_dict.
    Returns a dict keyed by condition with the linear ('avg') and dB ('db') feature rows, and the per-epoch PSDs.
    """
    results = {}
    psd_all = {}
    psd_avg = {}
    for eye, epochs in epochs_dict.items():

        if len(epochs) == 0:
            print(f"[DROPPED] Subject has no valid epochs for {eye}.")
            continue

        if epochs.metadata is None or 'eyes' not in epochs.metadata.columns:
            epochs.metadata = pd.DataFrame({'eyes': [eye] * len(epochs)})
        else:
            epochs.metadata['eyes'] = eye

        avg_features, avg_featuresith_db, psd_all[eye], psd_avg[eye] = compute_psd_features(epochs)
        results[eye] = {
            'avg': avg_features,
            'db': avg_featuresith_db
        }

    if not results:
        print("[DEBUG] No usable PSD results for this subject.")
        return None, None

    else:
        return results, psd_all


def load_subject_epochs(subj, origin, eyes):
    """
    Load the epochs of one subject from its folder.
    Looks for {subj}_eo_epo.fif and {subj}_ec_epo.fif and returns a dict keyed by condition, or None.
    """
    subj_folder = os.path.join(origin, subj, eyes.lower())
    epochs_dict = {}
    eo_path = os.path.join(subj_folder, f"{subj}_eo_epo.fif")
    ec_path = os.path.join(subj_folder, f"{subj}_ec_epo.fif")

    fif_path = os.path.join(subj_folder, f"{subj}_{eyes.lower()}_epo.fif")
    if not os.path.exists(fif_path):
        print(f"[SKIPPING] {eyes} file missing for subject {subj}")
        return None

    if os.path.exists(eo_path):
        try:
            epochs_dict['eo'] = mne.read_epochs(eo_path, verbose=False)
            print(f"Loaded eyes open epochs for {subj}")
        except Exception as e:
            print(f"Error loading {eo_path}: {e}")
    if os.path.exists(ec_path):
        try:
            epochs_dict['ec'] = mne.read_epochs(ec_path, verbose=False)
            print(f"Loaded eyes closed epochs for {subj}")
        except Exception as e:
            print(f"Error loading {ec_path}: {e}")

    if not epochs_dict:
        print(f"[Skipping] No valid EO/EC epochs found for {subj}.")
        return None

    return epochs_dict


def process_single_patient(subj, origin, eyes):
    """Compute the features of a single subject; returns (results, psd_all) or (None, None)."""
    epochs_dict = load_subject_epochs(subj, origin, eyes)
    if epochs_dict is None:
        print(f"No valid epochs found for {subj}. Skipping.")
        return None, None
    print(f"\n[START] Processing features for {subj}")
    results, psd_all = process_subject_features_by_eye(epochs_dict)
    if results is None:
        print(f"[SKIPPING] No usable epochs in PSD for {subj}.")
        return None, None
    print(f"[COMPLETE] Feature extraction for {subj}")
    return results, psd_all


def main():
    parser = argparse.ArgumentParser(description="Welch PSD features of epoched resting-state EEG")
    parser.add_argument('--counts', required=True, help="CSV with a diagnosis column")
    parser.add_argument('--project_root', required=True, help="Directory containing one folder per diagnosis")
    parser.add_argument('--epoch_len', type=int, default=8, help="Epoch length in seconds")
    parser.add_argument('--ica', action='store_true', help="Use the epochs preprocessed with ICA (_ICA folders)")
    args = parser.parse_args()

    diagnoses = pd.read_csv(args.counts, low_memory=False)
    suffix = '_ICA' if args.ica else ''

    for diag in diagnoses['diagnosis'].unique():
        print(f"\n ============ [START] Processing features for {diag.upper()} ============ \n")

        for eyes in ['EO', 'EC']:
            print(f"\nProcessing features for {diag} with {eyes} condition")
            origin = os.path.join(args.project_root, diag, f'{eyes}_epochs_{args.epoch_len}s{suffix}')
            destination = os.path.join(origin, 'features', f'psd_{WINDOW_SEC}s_welch')
            os.makedirs(destination, exist_ok=True)

            subjects = [subj for subj in os.listdir(origin) if os.path.isdir(os.path.join(origin, subj))]
            subjects.sort()

            print(f"Found {len(subjects)} subjects in {origin}")
            avg_acc = {'eo': [], 'ec': []}
            db_acc = {'eo': [], 'ec': []}

            for subj in subjects:
                res, psd_all = process_single_patient(subj, origin, eyes)
                if res is None:
                    print(f"[SKIPPING] No valid epochs found for {subj} with {eyes}.")
                    continue
                for eye, out in res.items():
                    subject_info = get_subject_info(psd_all[eye], subj, eyes, origin, args.epoch_len)
                    if eye in avg_acc:
                        avg_df = out['avg']
                        avg_df = avg_df.assign(subject=subj, **subject_info)
                        cols = ['subject', 'sex', 'age', 'site', 'montage', 'n_channels', 'rs_time', 'n_epochs'] + \
                            [col for col in avg_df.columns if col not in ['subject', 'montage', 'n_channels', 'sex', 'age', 'site']]
                        avg_df = avg_df[cols]
                        avg_acc[eye].append(avg_df)
                    if eye in db_acc:
                        epoch_df = out['db']
                        epoch_df = epoch_df.assign(subject=subj, **subject_info)
                        cols = ['subject', 'sex', 'age', 'site', 'montage', 'n_channels', 'rs_time', 'n_epochs'] + \
                            [col for col in epoch_df.columns if col not in ['subject', 'montage', 'n_channels', 'sex', 'age', 'site']]
                        epoch_df = epoch_df[cols]
                        db_acc[eye].append(epoch_df)

            for eye in ['eo', 'ec']:
                if avg_acc[eye]:
                    cleaned = [df.loc[:, ~df.columns.duplicated()] for df in avg_acc[eye]]
                    avg_df_all = pd.concat(cleaned, ignore_index=True)
                    csv_file = os.path.join(destination, f"PSD_avg_{eye}.csv")
                    avg_df_all.to_csv(csv_file, index=False)
                    print(f"Saved averaged features for {eye} to {csv_file}")

                if db_acc[eye]:
                    cleaned_db = [df.loc[:, ~df.columns.duplicated()] for df in db_acc[eye]]
                    epoch_df_all = pd.concat(cleaned_db, ignore_index=True)
                    csv_file = os.path.join(destination, f"PSD_avgdB_{eye}.csv")
                    epoch_df_all.to_csv(csv_file, index=False)
                    print(f"Saved epoch features for {eye} to {csv_file}")


if __name__ == "__main__":
    main()
