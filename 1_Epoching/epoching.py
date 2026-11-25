"""Epoch preprocessed resting-state EEG into fixed-length epochs.

Reads a master CSV of PREP-processed recordings (one row per subject), applies a
0.5-50 Hz band-pass filter, resamples, re-references to the average, optionally
removes ocular components with ICA, and cuts the recording into non-overlapping
epochs for one eyes condition. Epochs are rejected when the 95th percentile,
across channels, of the peak-to-peak amplitude exceeds the threshold.

Inputs:  master CSV, one row per recording, prepared by the user, with the columns
           NEW_ID                unique subject identifier
           age, sex, site        demographics and acquisition site, copied to the epoch metadata
           eventsjson            path of the events sidecar JSON of the recording
           eventspath            path of the events file of the recording
           Preprocessed_file_dir path of the _prep.fif written by prep_eeg.py
           sampling_frequency    sampling frequency of the original recording in Hz
           rs_time               duration of the resting-state recording in seconds
         An optional column placement_scheme (label of the electrode system) is carried to the metadata.
Outputs: per subject, <destination>/<NEW_ID>/<eyes>/ with <NEW_ID>_<eyes>_epo.fif,
         <NEW_ID>_<eyes>_prep.fif and <NEW_ID>_metadata.csv; in <destination>,
         epoch_lengths_summary.csv and <EC|EO>_Epoch_lengths_summary.csv.

Usage:
    python epoching.py --control control --eyes ec --event_code 1 \
        --masterpath control_ec.csv --destination EC_epochs_8s --runica 0
"""

import argparse
import ast
import os
import warnings

import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA


def epochs_p95(*args, reject=None, **kw):
    """mne.Epochs followed by the peak-to-peak rule: an epoch is rejected when the 95th percentile across channels
    of the per-channel peak-to-peak amplitude exceeds the threshold (reject['eeg'], in volts; 500e-6 = 500 uV)."""
    ep = mne.Epochs(*args, reject=None, **kw)
    if reject is not None and len(ep) > 0:
        data = ep.get_data()
        ptp = np.percentile(data.max(axis=2) - data.min(axis=2), 95, axis=1)
        ep.drop(np.where(ptp > reject["eeg"])[0], reason="P95_CH_PTP", verbose=False)
    return ep


def parse_args():
    parser = argparse.ArgumentParser(description="Fixed-length epoching for one eyes condition")
    parser.add_argument('--control',       required=True, help="Diagnostic group name")
    parser.add_argument('--eyes',          choices=['eo', 'ec'], required=True)
    parser.add_argument('--event_code',    type=int, required=True, help="1 for eyes closed, 2 for eyes open")
    parser.add_argument('--masterpath',    required=True, help="Master CSV of preprocessed recordings")
    parser.add_argument('--destination',   required=True, help="Output directory")
    parser.add_argument('--resamp_freq',   type=int, default=200)
    parser.add_argument('--epoch_duration', type=int, default=8, help="Epoch length in seconds")
    parser.add_argument('--h_freq',        type=float, default=50.0)
    parser.add_argument('--l_freq',        type=float, default=0.5)
    parser.add_argument('--plots',         action='store_true')
    parser.add_argument('--baseline_correction', nargs='?', default=None,
                        type=lambda x: tuple(map(float, x.split(','))) if x else None)
    parser.add_argument('--amp_reject',    type=str, default="{'eeg': 500e-6}",
                        help="Peak-to-peak rejection threshold in volts")
    parser.add_argument('--trialtypekeys', nargs='+', default=['trial_type', 'type', 'trial', 'task'],
                        help="Event-file columns searched for the eyes label")
    parser.add_argument('--detrend',       type=int, default=0, help="0 removes the DC offset, 1 removes a linear trend")
    parser.add_argument('--runica',        type=int, default=0, help="1 applies ICA removal of ocular components")
    return parser.parse_args()


args = parse_args()
CONTROLKEY = args.control
EYES = args.eyes
EVENT_CODE = args.event_code
MASTERPATH = args.masterpath
DESTINATION = args.destination
RESAMP_FREQ = args.resamp_freq
EPOCH_DURATION = args.epoch_duration
H_FREQ = args.h_freq
L_FREQ = args.l_freq
PLOTS = args.plots
BASELINE_CORRECTION = args.baseline_correction
AMP_REJECT = ast.literal_eval(args.amp_reject)
TRIALTYPEKEYS = args.trialtypekeys
DETREND = args.detrend
RUNICA = args.runica == 1

if RUNICA:
    DESTINATION = DESTINATION + '_ICA'
    os.makedirs(DESTINATION, exist_ok=True)

warnings.filterwarnings("ignore", category=UserWarning, module="mne")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="mne")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="mne")
warnings.filterwarnings("ignore", message=".*highly fragmented.*")


def epoch_processing(raw, l_freq, h_freq,
                     resample_sfreq=None,
                     additional_filter=True,
                     apply_baseline=False,
                     baseline_interval=None, plot_filt=True):
    if apply_baseline:
        if baseline_interval is None:
            print("Applying default baseline correction (using 'auto').")
            raw.apply_baseline(baseline='auto')
        else:
            print(f"Applying baseline correction with interval {baseline_interval}.")
            raw.apply_baseline(baseline=baseline_interval)

    if additional_filter:
        print(f"Applying additional bandpass filtering between {l_freq} Hz and {h_freq} Hz.")
        raw.filter(l_freq, h_freq, fir_design='firwin', pad='edge', verbose=False)

    if resample_sfreq is not None:
        print(f"Resampling epochs to {resample_sfreq} Hz.")
        raw = raw.resample(resample_sfreq, npad="auto")

    return raw


def fixed_length_epochs(prepprep, subj, eyes, metadata_df, event_code=EVENT_CODE):
    samples_per_epoch = int(EPOCH_DURATION * RESAMP_FREQ)
    total_samples = prepprep.n_times
    if isinstance(total_samples, list):
        max_total_samples = max(total_samples)
    else:
        max_total_samples = total_samples
    n_epochs = int(max_total_samples // samples_per_epoch)

    events_array = []
    for i in range(int(n_epochs)):
        start_sample = i * samples_per_epoch
        end_sample = start_sample + samples_per_epoch
        if end_sample <= total_samples:
            events_array.append([start_sample, 0, event_code])
    if len(events_array) == 0:
        return None
    metadata_new = pd.concat([metadata_df] * int(len(events_array)), ignore_index=True)
    epoch = epochs_p95(prepprep,
                       np.array(events_array),
                       event_id={eyes: event_code},
                       tmin=0, tmax=EPOCH_DURATION,
                       baseline=BASELINE_CORRECTION,
                       preload=True, metadata=metadata_new,
                       reject=AMP_REJECT,
                       verbose=False,
                       detrend=DETREND)

    return epoch, metadata_new


def process_df(df, eyes=EYES):
    epoch = None
    epoch_lengths = []
    eo_epoch_lengths = []
    ec_epoch_lengths = []

    for subj in df['NEW_ID']:
        metadata_new = []
        master_row = df[df['NEW_ID'] == subj].iloc[0].fillna('')

        subject_dir = os.path.join(DESTINATION, f"{subj}")
        os.makedirs(subject_dir, exist_ok=True)

        events_json = master_row['eventsjson']
        events_filename = master_row['eventspath']
        prep_filename = master_row['Preprocessed_file_dir']
        if not prep_filename or not os.path.exists(prep_filename):
            print(f"File {prep_filename} does not exist. Skipping subject {subj}.")
            continue

        if not events_filename or not os.path.exists(events_filename):
            print(f"[EVENTS CHECK] File {events_filename} does not exist for subject {subj}.")

        if not events_json or not os.path.exists(events_json):
            print(f"[EVENTS JSON CHECK] File {events_json} does not exist for subject {subj}.")

        print(f'[START] Processing subject {subj}')

        try:
            prep = mne.io.read_raw_fif(master_row['Preprocessed_file_dir'], preload=True, verbose=False)
        except Exception as e:
            print(f"[ERROR] Could not read raw file for subject {subj}: {e}")
            continue

        prep.pick_types(eeg=True, exclude='bads', verbose=False)
        # Remove the DC offset of each channel
        prep._data -= np.mean(prep._data, axis=1, keepdims=True)

        # Band-pass filter, resample, then average reference
        prep_eeg = epoch_processing(prep, resample_sfreq=RESAMP_FREQ,
                                    additional_filter=True, l_freq=L_FREQ, h_freq=H_FREQ,
                                    apply_baseline=False, plot_filt=PLOTS)

        prepprep, _ = mne.set_eeg_reference(prep_eeg, 'average', verbose=False)

        if RUNICA:
            print('Applying ICA to remove ocular artifacts (EOG/VEOG)...')

            # ICA is fitted on a 1 Hz high-passed copy and applied to the unfiltered data
            hp = prepprep.copy().filter(l_freq=1.0, h_freq=None, picks='eeg', verbose=False)
            ica = ICA(n_components=None, random_state=42, method='fastica')
            ica.fit(hp, picks='eeg')

            # EOG reference: EOG channel if present, else Fpz, else the mean of Fp1 and Fp2
            if mne.pick_types(hp.info, eog=True).size > 0:
                eog_inds, scores = ica.find_bads_eog(hp)
                eog_source = 'EOG-type'
            elif 'Fpz' in hp.ch_names:
                eog_inds, scores = ica.find_bads_eog(hp, ch_name='Fpz')
                eog_source = 'Fpz'
            elif {'Fp1', 'Fp2'}.issubset(hp.ch_names):
                eog_inds, scores = ica.find_bads_eog(hp, ch_name=['Fp1', 'Fp2'])
                eog_source = 'mean(Fp1,Fp2)'
            else:
                eog_inds, scores, eog_source = [], [], 'none'

            ica.exclude = eog_inds
            print(f"[INFO] EOG ref: {eog_source} | excluded ICs: {eog_inds}")

            prepprep = ica.apply(prepprep.copy())

        metadata_dict = {key.lower(): value for key, value in master_row.to_dict().items()}
        metadata_dict['ogsfreq'] = master_row['sampling_frequency']
        metadata_df = pd.DataFrame([metadata_dict])
        metadata_df['rs_time'] = master_row['rs_time']
        metadata_df['resampfreq'] = RESAMP_FREQ
        metadata_df['eyes'] = eyes

        epoch_eo = None
        epoch_ec = None

        original_sfreq = master_row['sampling_frequency']

        if isinstance(events_filename, str) and os.path.exists(events_filename):
            df_events = pd.read_csv(events_filename, sep='\t')
            df_events['sample'] = (df_events['onset'] * original_sfreq).astype(int)

            def get_mask(df_events, keywords, eyes):
                for col in keywords:
                    if col in df_events.columns:
                        if eyes == "eo":
                            return df_events[col].apply(lambda x: isinstance(x, str) and ('eo' in x.lower() or 'open' in x.lower()))
                        else:
                            return df_events[col].apply(lambda x: isinstance(x, str) and ('ec' in x.lower() or 'closed' in x.lower()))
                return pd.Series([False] * len(df_events), index=df_events.index)

            if eyes == 'ec':
                mask = get_mask(df_events, TRIALTYPEKEYS, eyes)
                event_code = 1
            else:
                mask = get_mask(df_events, TRIALTYPEKEYS, eyes)
                event_code = 2

            # Events file without target events: fixed-length segmentation of the whole recording
            if mask.sum() == 0:
                print(f"No '{eyes}' events found in TSV; falling back to fixed-length segmentation.")
                epoch, metadata_new = fixed_length_epochs(prepprep, subj, eyes, metadata_df, event_code)
                if epoch is None:
                    print(f"[EVENTS.CSV : True, TARGET EVENTS: False] No epochs generated for subject {subj}; skipping.")
                    continue

            # Events file with target events: epochs are cut inside the marked eyes-condition blocks
            else:
                samples_per_epoch = int(EPOCH_DURATION * RESAMP_FREQ)
                total_samples = prepprep.n_times

                # derived_mask is 1 at the onset and -1 at the offset of each marked eyes-condition block
                mask_num = mask.astype(int).to_numpy()
                derived_mask = np.diff(mask_num, prepend=0).astype(int)

                if df_events.loc[derived_mask == 1, 'onset'].to_numpy().size != 0 and df_events.loc[derived_mask == -1, 'onset'].to_numpy().size != 0:
                    start_times = df_events.loc[derived_mask == 1, 'onset'].to_numpy()
                    stop_times = df_events.loc[derived_mask == -1, 'onset'].to_numpy()
                else:
                    start_times = 0
                    stop_times = total_samples

                if isinstance(start_times, int) or isinstance(stop_times, int):
                    start_times = np.array([start_times])
                    stop_times = np.array([stop_times])

                n_pairs = min(len(start_times), len(stop_times))
                start_times = start_times[:n_pairs]
                stop_times = stop_times[:n_pairs]

                global_start = start_times.min()
                global_stop = stop_times.max()

                # Epoch starts are aligned to multiples of the epoch length inside the marked blocks
                first_epoch = np.ceil(global_start / EPOCH_DURATION) * EPOCH_DURATION
                last_epoch = np.floor((global_stop - EPOCH_DURATION) / EPOCH_DURATION) * EPOCH_DURATION

                if last_epoch >= first_epoch:
                    epoch_starts = np.arange(first_epoch, last_epoch + 1e-8, EPOCH_DURATION)
                else:
                    epoch_starts = np.array([])

                events_array = [[int(t0 * RESAMP_FREQ), 0, event_code] for t0 in epoch_starts if (int(t0 * RESAMP_FREQ) + samples_per_epoch) <= total_samples]

                if len(events_array) == 0:
                    try:
                        epoch, metadata_new = fixed_length_epochs(prepprep, subj, eyes, metadata_df, event_code)
                        if epoch is None:
                            print(f"[EVENTS.CSV : True, TARGET EVENTS: True] No epochs generated for subject {subj}; skipping.")
                            continue
                    except Exception as e:
                        print(f"Error during fixed-length segmentation for subject {subj}: {e}")
                        continue

                if len(metadata_new) == 0:
                    metadata_new = pd.concat([metadata_df] * int(len(events_array)), ignore_index=True)

                if epoch is None:
                    epoch = epochs_p95(prepprep,
                                       np.array(events_array),
                                       event_id={eyes: event_code},
                                       tmin=0, tmax=EPOCH_DURATION,
                                       baseline=BASELINE_CORRECTION,
                                       preload=True, metadata=metadata_new,
                                       reject=AMP_REJECT,
                                       verbose=False,
                                       detrend=DETREND)

        # No events file: fixed-length segmentation of the whole recording
        else:
            event_code = EVENT_CODE
            print(f"events.tsv file '{events_filename}' not found. Using fixed-length segmentation.")
            samples_per_epoch = int(EPOCH_DURATION * RESAMP_FREQ)
            total_samples = prepprep.n_times
            if isinstance(total_samples, list):
                max_total_samples = max(total_samples)
            else:
                max_total_samples = total_samples
            n_epochs = int(max_total_samples // samples_per_epoch)
            events_array = []
            for i in range(int(n_epochs)):
                start_sample = i * samples_per_epoch
                end_sample = start_sample + samples_per_epoch
                if end_sample <= total_samples:
                    events_array.append([start_sample, 0, event_code])

            if len(events_array) == 0:
                print(f"[EVENTS.CSV : False] No epochs generated for subject {subj}; skipping.")
                continue
            metadata_new = pd.concat([metadata_df] * int(len(events_array)), ignore_index=True)

            epoch = epochs_p95(prepprep,
                               np.array(events_array),
                               event_id={eyes: event_code},
                               tmin=0, tmax=EPOCH_DURATION,
                               baseline=BASELINE_CORRECTION,
                               preload=True, metadata=metadata_new,
                               reject=AMP_REJECT,
                               verbose=False,
                               detrend=DETREND)

        subject_dir = os.path.join(DESTINATION, subj, eyes)
        os.makedirs(subject_dir, exist_ok=True)

        if epoch is not None:
            total_epochs = len(epoch)
            n_initial = len(epoch.drop_log)
            # Fraction of candidate epochs kept after rejection
            pct_retained = total_epochs / n_initial if n_initial > 0 else 0.0
            reject_info = epoch.reject

            if eyes == 'ec':
                epoch_ec = epoch.copy()
                file_path = os.path.join(subject_dir, f"{subj}_ec_epo.fif")
                epoch_ec.save(file_path, overwrite=True, verbose=False)
                ec_len = len(epoch_ec)

                epoch_lengths.append({
                    'subject': subj,
                    'eyes': eyes,
                    'epoch_duration': EPOCH_DURATION,
                    'epochs_ec': ec_len,
                    'epochs_eo': 0,
                    'total_epochs': total_epochs,
                    'og_epochs': n_initial,
                    'pct_retained': pct_retained,
                    'reject': reject_info
                })
                ec_epoch_lengths.append({
                    'subject': subj,
                    'eyes': eyes,
                    'epoch_duration': EPOCH_DURATION,
                    'epochs_ec': ec_len,
                    'total_epochs': total_epochs,
                    'og_epochs': n_initial,
                    'pct_retained': pct_retained,
                    'reject': reject_info
                })

            elif eyes == 'eo':
                epoch_eo = epoch.copy()
                file_path = os.path.join(subject_dir, f"{subj}_eo_epo.fif")
                epoch_eo.save(file_path, overwrite=True, verbose=False)
                eo_len = len(epoch_eo)

                epoch_lengths.append({
                    'subject': subj,
                    'eyes': eyes,
                    'epoch_duration': EPOCH_DURATION,
                    'epochs_ec': 0,
                    'epochs_eo': eo_len,
                    'total_epochs': total_epochs,
                    'og_epochs': n_initial,
                    'pct_retained': pct_retained,
                    'reject': reject_info
                })
                eo_epoch_lengths.append({
                    'subject': subj,
                    'eyes': eyes,
                    'epoch_duration': EPOCH_DURATION,
                    'epochs_eo': eo_len,
                    'total_epochs': total_epochs,
                    'og_epochs': n_initial,
                    'pct_retained': pct_retained,
                    'reject': reject_info
                })

            metadata_df.to_csv(os.path.join(subject_dir, f"{subj}_metadata.csv"), index=False)

            prepped_filename = f"{subj}_{eyes}_prep.fif"
            prepped_filepath = os.path.join(subject_dir, prepped_filename)
            prepprep.save(prepped_filepath, overwrite=True, verbose=False)
            print(f'[SAVED] Epochs for {subj} at: {file_path}')
        else:
            print(f"[LAST CHANCE] No epochs generated for subject {subj}; skipping.")
            continue
        print(f'[N. EPOCHS] tot.: {len(epoch)}, EO: {len(epoch_eo) if epoch_eo is not None else 0}, EC: {len(epoch_ec) if epoch_ec is not None else 0}')
        print(f'[END] Processing subject {subj}')

    return epoch_lengths, eo_epoch_lengths, ec_epoch_lengths


training_df = pd.read_csv(MASTERPATH)

print(f'[SET-UP VARIABLES CHECK] Global variables detected: {CONTROLKEY}, {EYES}, {EVENT_CODE}, {MASTERPATH}, {DESTINATION}, {RESAMP_FREQ}, {EPOCH_DURATION}')
print(f"[EPOCHING '{EYES}'] Number of subjects in this set is: {len(training_df)}")

if len(training_df) == 0:
    print(f'[ABORT EPOCHING] No subjects with condition {CONTROLKEY} and eyes: {EYES.upper()}')

epoch_lengths, eo_epoch_lengths, ec_epoch_lengths = process_df(training_df, eyes=EYES)

summary_df = pd.DataFrame(epoch_lengths)
summary_csv_path = os.path.join(DESTINATION, "epoch_lengths_summary.csv")
summary_df.to_csv(summary_csv_path, index=False)
print(f"Total number of epochs processed per subject saved to: {summary_csv_path}")

if EYES == 'ec':
    summary_df = pd.DataFrame(ec_epoch_lengths)
    summary_df.to_csv(os.path.join(DESTINATION, "EC_Epoch_lengths_summary.csv"), index=False)
elif EYES == 'eo':
    summary_df = pd.DataFrame(eo_epoch_lengths)
    summary_df.to_csv(os.path.join(DESTINATION, "EO_Epoch_lengths_summary.csv"), index=False)
