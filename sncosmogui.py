import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
import numpy as np
import pandas as pd
from astropy.table import Table, vstack
import matplotlib.pyplot as plt
import sncosmo

def load_aij_calibrated(file_path, band, zpsys):
    df = pd.read_csv(file_path, sep='\t')
    if len(df.columns) == 1:
        df = pd.read_csv(file_path, sep=r'\s+|,', engine='python')
    df.columns = df.columns.str.strip()

    mag = df['Source_AMag_T1'].values
    mag_err = df['Source_AMag_Err_T1'].values
    zp = 25.0

    flux = 10 ** (-0.4 * (mag - zp))
    fluxerr = flux * (np.log(10) / 2.5) * mag_err

    t = Table()
    t['time'] = df['JD_UTC'].values - 2400000.5
    t['band'] = band
    t['flux'] = flux
    t['fluxerr'] = fluxerr
    t['zp'] = zp
    t['zpsys'] = zpsys

    valid = np.isfinite(t['time']) & np.isfinite(t['flux']) & np.isfinite(t['fluxerr']) & (t['fluxerr'] > 0)
    return t[valid]

def fit_type_1a(data, z_spec):
    """Fits a Type Ia supernova using the SALT2 model."""
    dust = sncosmo.CCM89Dust()
    model = sncosmo.Model(
        source='salt2',
        effects=[dust],
        effect_names=['mw'],
        effect_frames=['obs']
    )
    # Set small default Milky Way dust reddening
    model.set(mwebv=0.02)

    t_min, t_max = data['time'].min(), data['time'].max()
    bounds = {
        't0': (t_min - 15, t_max + 15),
        'x1': (-3.0, 3.0),
        'c': (-0.3, 0.3)
    }

    # If the user entered 0 for z, let SALT2 fit z from the light curve; otherwise lock z
    if z_spec > 0:
        model.set(z=z_spec)
        vparams = ['t0', 'x0', 'x1', 'c']
        z_label = f"Fixed z = {z_spec}"
    else:
        vparams = ['z', 't0', 'x0', 'x1', 'c']
        bounds['z'] = (0.001, 0.5)
        z_label = "Fitted z (Free)"

    res, fit_mod = sncosmo.fit_lc(data, model, vparams, bounds=bounds)
    rchi2 = res.chisq / res.ndof
    peak_B = fit_mod.source_peakmag('bessellb', 'vega')

    lines = [
        f"=== Type Ia SALT2 Fit Results ({z_label}) ===",
        f"Reduced chi^2 (chi2/dof) = {rchi2:.2f}",
        f"Peak Rest-Frame B Mag (Vega) = {peak_B:.3f}\n"
    ]
    for param, val in zip(res.param_names, res.parameters):
        err = res.errors.get(param, 0.0)
        lines.append(f"{param:10s} = {val:.5e} +/- {err:.5e}")

    return "\n".join(lines), res, fit_mod, f"Multi-Band Type Ia SALT2 Fit ({z_label})"

def fit_type_2(data, z_spec):
    """Searches SNCosmo's Type II templates using a fixed spectroscopic redshift."""
    if z_spec <= 0:
        raise ValueError("Type II supernova fits require a known spectroscopic redshift (z > 0).")

    t_min = data['time'].min()
    sources_meta = Table(sncosmo.models._SOURCES.get_loaders_metadata())
    type2_names = []
    for row in sources_meta:
        sn_type = str(row['type']).strip()
        name = str(row['name']).strip()
        if sn_type in ['SN II', 'SN IIP', 'SN IIL', 'SN IIn']:
            if name.startswith('v19-') and not name.endswith('-corr'):
                continue
            if name not in type2_names:
                type2_names.append(name)

    dust = sncosmo.CCM89Dust()
    results = []

    for name in type2_names:
        try:
            model = sncosmo.Model(
                source=name,
                effects=[dust],
                effect_names=['host'],
                effect_frames=['rest']
            )
            model.set(z=z_spec)

            res, fit_mod = sncosmo.fit_lc(
                data, model,
                ['t0', 'amplitude', 'hostebv'],
                bounds={
                    't0': (t_min - 20, t_min + 25),
                    'hostebv': (0.0, 0.5)
                }
            )
            rchi2 = res.chisq / res.ndof
            t0_val = res.parameters[res.param_names.index('t0')]
            ebv_val = res.parameters[res.param_names.index('hostebv')]
            results.append((rchi2, name, t0_val, ebv_val, res, fit_mod))
            print(results)
        except Exception as e:
            print(e)
            continue

    results.sort(key=lambda x: x[0])
    best_rchi2, best_name, _, _, best_res, best_mod = results[0]

    lines = [
        f"=== Top 5 Type II Template Matches (Fixed z = {z_spec}) ===\n"
    ]
    for rank, (rchi2, name, t0_val, ebv_val, _, _) in enumerate(results[:5], 1):
        lines.append(f"{rank}. {name:20s} | chi2/dof = {rchi2:6.2f} | t0 (MJD) = {t0_val:.2f} | host E(B-V) = {ebv_val:.3f}")

    lines.append(f"\n=== Best Overall Model: {best_name} ===")
    for param, val in zip(best_res.param_names, best_res.parameters):
        err = best_res.errors.get(param, 0.0)
        lines.append(f"{param:10s} = {val:.5e} +/- {err:.5e}")

    return "\n".join(lines), best_res, best_mod, f"Multi-Band Type II Fit: {best_name} (z = {z_spec})"

def main():
    root = tk.Tk()
    root.withdraw()

    messagebox.showinfo(
        "Supernova Light Curve Fitter",
        "Welcome! Next, select your three calibrated AstroImageJ tables:\n"
        "1. B-band table\n"
        "2. V-band table\n"
        "3. R-band table"
    )

    file_B = filedialog.askopenfilename(title="Select your B-band AstroImageJ table (.tbl)")
    if not file_B: return

    file_V = filedialog.askopenfilename(title="Select your V-band AstroImageJ table (.tbl)")
    if not file_V: return

    file_R = filedialog.askopenfilename(title="Select your R-band AstroImageJ table (.tbl)")
    if not file_R: return

    # Ask whether this is a Type Ia or Type II supernova
    sn_type = simpledialog.askstring(
        "Supernova Type",
        "Enter Supernova Type ('1a' or '2'):",
        initialvalue="2"
    )
    if not sn_type: return
    sn_type = sn_type.strip().lower()

    # Ask for redshift (allow 0 for Type Ia if the student wants to fit z from the light curve)
    z_prompt = (
        "Enter spectroscopic redshift z\n(or enter 0 to fit z directly from the Type Ia light curve):"
        if "1" in sn_type else
        "Enter host galaxy spectroscopic redshift (z):"
    )
    z_spec = simpledialog.askfloat(
        "Redshift (z)",
        z_prompt,
        initialvalue=0.00384 if "2" in sn_type else 0.0,
        minvalue=0.0,
        maxvalue=1.5
    )
    if z_spec is None: return

    try:
        data = vstack([
            load_aij_calibrated(file_B, 'bessellb', 'vega'),
            load_aij_calibrated(file_V, 'bessellv', 'vega'),
            load_aij_calibrated(file_R, 'sdssr', 'ab')
        ])
    except Exception as e:
        messagebox.showerror("File Error", f"Could not read one of the tables:\n{e}")
        return

    print("Running SNCosmo fit... Please wait.")
    try:
        if "1" in sn_type:
            summary_text, best_res, best_mod, plot_title = fit_type_1a(data, z_spec)
        elif "2" in sn_type:
            summary_text, best_res, best_mod, plot_title = fit_type_2(data, z_spec)
        else:
            messagebox.showerror("Invalid Type", "Please enter either '1a' or '2'.")
            return
    except Exception as e:
        messagebox.showerror("Fit Error", f"Model fitting failed:\n{e}")
        return

    print("\n" + summary_text)

    with open("fit_results_summary.txt", "w") as f:
        f.write(summary_text)

    fig = sncosmo.plot_lc(data, model=best_mod, errors=best_res.errors)
    plt.suptitle(plot_title, y=1.02)
    fig.savefig("light_curve_fit.png", dpi=300, bbox_inches='tight')

    messagebox.showinfo(
        "Analysis Complete!",
        summary_text + "\n\n(Saved 'fit_results_summary.txt' and 'light_curve_fit.png' in your folder.)"
    )
    plt.show()

if __name__ == "__main__":
    main()
