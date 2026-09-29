"""Render Fig. 3 (conditional source quadrupole in the strain eigenframe) and supplementary Fig. S4 (Burgers vortex) from the
eigenframe and Burgers records in data/campaigns and data/burgers.  Writes results/figures/."""
import json, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; FIG = ROOT / 'results/figures'; FIG.mkdir(parents=True, exist_ok=True)
PLABELS = ['0–1', '1–2', '2–4', '4–8', '8–16', '≥16']
CB = plt.get_cmap('viridis')(np.linspace(.08, .85, 6))
OKABE = ['#0072B2', '#E69F00', '#009E73']
DIRN = [r'$\lambda_1$ (extensional)', r'$\lambda_2$ (intermediate)', r'$\lambda_3$ (compressive)']
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 7.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'lines.linewidth': 1.1})


def panels(axes):
    for j, ax in enumerate(np.asarray(axes).ravel()):
        ax.text(.02, .98, '(' + chr(97 + j) + ')', transform=ax.transAxes, ha='left', va='top', fontweight='bold')


def save(fig, name):
    fig.savefig(FIG / (name + '.pdf')); fig.savefig(FIG / (name + '.png'), dpi=200); plt.close(fig)


def fig_eigenframe(A, name):
    r = np.array(A['radii_eta']); s = np.array(A['s_grid'])
    fig, axes = plt.subplots(3, 3, figsize=(6.8, 6.4), layout='constrained', sharex='row'); panels(axes)
    for b in A['bins']:
        col = CB[b['bin']]; m = np.array(b['mean_bn_i']); ms = np.array(b['mean_bn_i_s'], float); rs = np.array(b['rms_bn_i_s'], float)
        # the lowest bin is normalised by very small |S|^3 and its conditional mean is dominated by a few K~0.07 events: thin dashed
        kw = dict(color=col, lw=.7, ls='--', alpha=.9) if b['bin'] == 0 else dict(color=col)
        for i in range(3):
            axes[0, i].plot(r, m[:, i], label=PLABELS[b['bin']], **kw)
            axes[1, i].plot(s, ms[:, i], **kw)
            axes[2, i].plot(s, rs[:, i], **kw)
    for i in range(3):
        axes[0, i].set(xscale='log', xlabel=r'$r/\eta$'); axes[1, i].set(xscale='log', xlabel=r'$s=r/\eta_{\rm loc}$'); axes[2, i].set(xscale='log', xlabel=r'$s=r/\eta_{\rm loc}$')
        for row in range(2): axes[row, i].axhline(0, color='k', lw=.6, ls=':')
        axes[0, i].set_title(DIRN[i], fontsize=9, pad=3)
        axes[1, i].axvline(8, color='k', lw=.6, ls='--'); axes[2, i].axvline(8, color='k', lw=.6, ls='--')
    axes[0, 0].set_ylabel(r'$\langle b_i\rangle/|S|^{3}$'); axes[1, 0].set_ylabel(r'$\langle b_i\rangle/|S|^{3}$'); axes[2, 0].set_ylabel(r'$\langle b_i^{2}\rangle^{1/2}/|S|^{3}$')
    axes[0, 0].legend(ncol=2, title='$K$ bin', title_fontsize=7.5, loc='upper left', bbox_to_anchor=(.0, .93), frameon=False)
    save(fig, name)


def fig_burgers(Bz, A613, A1301):
    s613 = np.array(A613['s_grid_manuscript']); s1301 = np.array(A1301['s_grid_manuscript'])
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 4.3), layout='constrained'); panels(axes)
    order = ['axis', 'rB', '2rB', 'max_KS']; pretty = {'axis': 'axis', 'rB': r'$\rho=r_B$', '2rB': r'$\rho=2r_B$', 'max_KS': r'$\rho=\rho_*$ (max $K_S$)'}
    ls = {'axis': '-', 'rB': '--', '2rB': '-.', 'max_KS': ':'}
    ref = [v for v in Bz['vortex'] if v['Re_Gamma'] == 5]
    for v in ref:
        R = np.array(v['radii_rB']); b = np.array(v['b']) / abs(v['B_loc']); rem = np.array(v['remainder'])
        axes[0, 0].plot(R, b, color='k', ls=ls[v['label']], label=pretty[v['label']])
        axes[0, 1].plot(R, rem, color='k', ls=ls[v['label']])
    axes[0, 0].set(xscale='log', xlim=(.05, 100), xlabel=r'$r/r_B$', ylabel=r'$b(r)/|B_{\rm loc}|$'); axes[0, 0].axhline(0, color='k', lw=.6, ls=':')
    axes[0, 0].legend(frameon=False, loc='upper left', bbox_to_anchor=(.0, .9), handlelength=2.2)
    axes[0, 1].set(xscale='log', xlim=(.05, 100), ylim=(0, 1.6), xlabel=r'$R/r_B$', ylabel=r'$|B_{\rm ext}(R)|/|B_{\rm loc}|$'); axes[0, 1].axhline(.5, color='k', lw=.6, ls=':')
    axes[0, 1].text(.97, .93, r'all $Re_\Gamma$ (exact)', transform=axes[0, 1].transAxes, ha='right', va='top', fontsize=7.5)
    for k, label in enumerate(order):
        ax = axes.ravel()[2 + k]
        for b in A613['bins']:
            y = np.array(b['median_ratio_s'], float); ax.plot(s613, y, color=CB[b['bin']], lw=.7, alpha=.8)
        for b in A1301['bins']:
            y = np.array(b['median_ratio_s'], float); ax.plot(s1301, y, color=CB[b['bin']], lw=.7, alpha=.8, ls=(0, (1, 1)))
        for j, Re in enumerate([5, 20, 100]):
            v = [x for x in Bz['vortex'] if x['label'] == label and x['Re_Gamma'] == Re][0]
            R = np.array(v['radii_rB']) / v['eta_loc_over_rB']; ax.plot(R, v['remainder'], color=OKABE[j], lw=1.3, label=r'$Re_\Gamma=%d$' % Re)
        ax.axhline(.5, color='k', lw=.6, ls=':'); ax.set(xscale='log', xlim=(.3, 100), ylim=(0, 1.6), xlabel=r'$R/\eta_{\rm loc}$')
        ax.text(.97, .93, pretty[label], transform=ax.transAxes, ha='right', va='top', fontsize=7.5)
    axes[1, 0].set_ylabel(r'$|B_{\rm ext}(R)|/|B_{p}|$'); axes[0, 2].set_ylabel(r'$|B_{\rm ext}(R)|/|B_{p}|$')
    axes[0, 2].legend(frameon=False, loc='lower left', fontsize=7)
    axes[1, 0].text(.03, .1, 'thin: DNS bins\nC613 solid, C1301 dotted', transform=axes[1, 0].transAxes, ha='left', va='bottom', fontsize=6.5, color='.3')
    save(fig, 'figS4_burgers')


def macros(A613, A1301, Bz):
    m = {}
    f1 = lambda x: '%.1f' % x; f2 = lambda x: '%.2f' % x; f3 = lambda x: '%.3f' % x
    for tag, A in [('', A613), ('SFour', A1301)]:
        bins = A['bins']; b5 = bins[5]; r_eta = np.array(A['radii_eta'])
        m[f'RevQ{tag}CompShareMeanBFive'] = f2(b5['budget_tau3']['shell_share_of_mean_B_i'][2])
        m[f'RevQ{tag}ExtShareMeanBFive'] = f2(b5['budget_tau3']['shell_share_of_mean_B_i'][0])
        m[f'RevQ{tag}IntShareMeanBFive'] = f2(b5['budget_tau3']['shell_share_of_mean_B_i'][1])
        share = np.array([np.array(b['mean_square_share_i'])[7] for b in bins])
        m[f'RevQ{tag}CompMsShareMin'] = f2(share[:, 2].min()); m[f'RevQ{tag}CompMsShareMax'] = f2(share[:, 2].max())
        m[f'RevQ{tag}ExtMsShareMin'] = f2(share[:, 0].min()); m[f'RevQ{tag}ExtMsShareMax'] = f2(share[:, 0].max())
        m[f'RevQ{tag}IntMsShareMax'] = f2(share[:, 1].max())
        sf = np.array([b['systematic_fraction'] for b in bins]); m[f'RevQ{tag}SysFracMax'] = f2(sf.max())
        sfi = np.array([b['systematic_fraction_i'] for b in bins]); m[f'RevQ{tag}SysFracDirMax'] = f2(sfi.max())
        pk = np.array([[x[0] for x in b['peak_mean_s']] for b in bins]); pr = np.array([[x[0] for x in b['peak_mean_r_eta']] for b in bins])
        m[f'RevQ{tag}PeakSCompMinOneFive'] = f1(pk[1:, 2].min()); m[f'RevQ{tag}PeakSCompMaxOneFive'] = f1(pk[1:, 2].max())
        m[f'RevQ{tag}PeakSAllMinOneFive'] = f1(pk[1:].min()); m[f'RevQ{tag}PeakSAllMaxOneFive'] = f1(pk[1:].max())
        m[f'RevQ{tag}PeakRCompBinZero'] = f1(pr[0, 2]); m[f'RevQ{tag}PeakRCompBinFive'] = f1(pr[5, 2])
        m[f'RevQ{tag}PeakSSpreadOneFive'] = f2(pk[1:].max() / pk[1:].min()); m[f'RevQ{tag}PeakRSpreadOneFive'] = f2(pr[1:].max() / pr[1:].min())
        for i, nm in enumerate(['Ext', 'Int', 'Comp']):
            fitm = A['peak_fits'][f'mean_dir{i + 1}']; fitr = A['peak_fits'][f'rms_dir{i + 1}']; cim = A['peak_fits_ci95'][f'mean_dir{i + 1}']; cir = A['peak_fits_ci95'][f'rms_dir{i + 1}']
            m[f'RevQ{tag}Slope{nm}Mean'] = f2(fitm['slope']); m[f'RevQ{tag}Slope{nm}MeanLo'] = f2(cim[0]); m[f'RevQ{tag}Slope{nm}MeanHi'] = f2(cim[1])
            m[f'RevQ{tag}Slope{nm}Rms'] = f2(fitr['slope']); m[f'RevQ{tag}Slope{nm}RmsLo'] = f2(cir[0]); m[f'RevQ{tag}Slope{nm}RmsHi'] = f2(cir[1])
            c = A['collapse'][f'mean_dir{i + 1}']
            m[f'RevQ{tag}Spread{nm}S'] = f2(c['s']['max_over_min']); m[f'RevQ{tag}Spread{nm}R'] = f2(c['r_eta']['max_over_min'])
            m[f'RevQ{tag}Spread{nm}SLo'] = f2(c['s_max_over_min_ci95'][0]); m[f'RevQ{tag}Spread{nm}SHi'] = f2(c['s_max_over_min_ci95'][1])
        od13 = np.array([np.array(b['mean_qn_eig_offdiag_12_13_23'])[:, 1] for b in bins]); dg = np.array([b['mean_qn_eig_diag'] for b in bins])
        m[f'RevQ{tag}OffDiagThirteenMax'] = f3(np.abs(od13).max()); m[f'RevQ{tag}DiagMeanMax'] = f3(np.abs(dg).max())
        od12 = np.array([np.array(b['mean_qn_eig_offdiag_12_13_23'])[:, 0] for b in bins]); od23 = np.array([np.array(b['mean_qn_eig_offdiag_12_13_23'])[:, 2] for b in bins])
        m[f'RevQ{tag}OffDiagTwelveMax'] = f3(np.abs(od12).max()); m[f'RevQ{tag}OffDiagTwentythreeMax'] = f3(np.abs(od23).max())
        cr = [b['median_ratio_s_crossing']['value'] for b in bins]; m[f'RevQ{tag}RatioSMin'] = f1(min(cr)); m[f'RevQ{tag}RatioSMax'] = f1(max(cr))
        axi = []
        for b in bins:
            d = np.array(b['mean_qn_eig_diag']); k = int(np.argmax(np.abs(d[:, 1]))); axi.append([d[k, 0] / d[k, 1], d[k, 2] / d[k, 1], float(np.sign(d[k, 1])), r_eta[k]])
        axi = np.array(axi); m[f'RevQ{tag}AxiRatioOneMin'] = f2(axi[1:, 0].min()); m[f'RevQ{tag}AxiRatioOneMax'] = f2(axi[1:, 0].max())
        m[f'RevQ{tag}AxiRatioThreeMin'] = f2(axi[1:, 1].min()); m[f'RevQ{tag}AxiRatioThreeMax'] = f2(axi[1:, 1].max())
        m[f'RevQ{tag}QtwoTwoPositiveBins'] = '%d' % int((axi[:, 2] > 0).sum())
        A['axisymmetry_about_e2'] = {'columns': ['q11/q22', 'q33/q22', 'sign q22', 'r_eta of max |q22|'], 'rows': axi.tolist(),
                                     'note': 'ratios of the bin-conditional mean normalised quadrupole diagonal at the radius of maximum |<q22>|; an axisymmetric quadrupole about e_2 has both ratios equal to -1/2'}
        cw = np.array([b['cos_omega_e_mean'] for b in bins]); m[f'RevQ{tag}CosOmegaIntFive'] = f2(cw[5, 1]); m[f'RevQ{tag}CosOmegaExtFive'] = f2(cw[5, 0])
        m[f'RevQ{tag}MeanBOverRmsFive'] = f2(b5['budget_tau3']['mean_B'] / b5['budget_tau3']['rms_B'])
    V = {(v['label'], v['Re_Gamma']): v for v in Bz['vortex']}
    m['RevQBurgersAxisRrB'] = f2(V[('axis', 5)]['remainder_crossing_first_rB']['value']); m['RevQBurgersAxisS'] = f1(V[('axis', 5)]['remainder_crossing_first_eta_loc']['value'])
    m['RevQBurgersAxisEtaLocOverRB'] = f2(V[('axis', 5)]['eta_loc_over_rB'])
    for lab, nm in [('rB', 'OneRB'), ('2rB', 'TwoRB'), ('max_KS', 'MaxKS')]:
        m[f'RevQBurgers{nm}RrB'] = f2(V[(lab, 5)]['remainder_crossing_first_rB']['value'])
        m[f'RevQBurgers{nm}RrBStable'] = f2(V[(lab, 5)]['remainder_crossing_stable_rB']['value'])
        for Re, rn in [(5, 'Five'), (20, 'Twenty'), (100, 'Hundred')]:
            m[f'RevQBurgers{nm}S{rn}'] = f1(V[(lab, Re)]['remainder_crossing_first_eta_loc']['value'])
            m[f'RevQBurgers{nm}SStable{rn}'] = f1(V[(lab, Re)]['remainder_crossing_stable_eta_loc']['value'])
            m[f'RevQBurgers{nm}KS{rn}'] = f2(V[(lab, Re)]['K_S_over_gamma2'])
    m['RevQBurgersRhoStar'] = f2(V[('max_KS', 5)]['rho_of_max_KS']); m['RevQBurgersRhoQZero'] = f2(V[('max_KS', 5)]['rho_where_Qloc_changes_sign'])
    m['RevQBurgersLadderErrMax'] = '%.0e' % max(abs(v['ladder_total_over_exact'] - 1) for v in Bz['vortex'])
    m['RevQBurgersLebedevMax'] = '%.0e' % max(max(v['quadrature']['lebedev5810_rel_diff_by_radius'][:120]) for v in Bz['vortex'])
    m['RevQBurgersPeakBrB'] = f2(V[('axis', 5)]['peak_b_rB'])
    m['RevQRBlocOverEtaLoc'] = f2(2 ** .25); m['RevQDNSCrossingInRBloc'] = f1(8 / 2 ** .25)
    m['RevQBurgersAxisRBOverEtaLoc'] = f2(3 ** .25)
    # s(rho0, Re) = [R_half(rho0)/r_B] (4 K_S/gamma^2)^{1/4}: Re_Gamma at which the rim points reach s = 8
    for lab, nm in [('2rB', 'TwoRB'), ('max_KS', 'MaxKS')]:
        Rh = V[(lab, 5)]['remainder_crossing_stable_rB']['value']; Srt5 = abs(V[(lab, 5)]['S_rt']) / 5
        KS_needed = (8 / Rh) ** 4 / 4; m[f'RevQBurgers{nm}ReForEight'] = f1(np.sqrt(max(KS_needed - .75, 0)) / Srt5)
    m['RevQLayerQ'] = '%.0f' % Bz['layer'][0]['Q_uniform']; m['RevQLayerQDev'] = '%.0e' % max(l['Q_max_abs_deviation'] for l in Bz['layer'])
    m['RevQLayerQtwoMax'] = '%.0e' % max(l['q2_max_abs_over_Q'] for l in Bz['layer'])
    lines = ['% Generated by code/fig_eigenframe_burgers.py']
    lines += ['\\newcommand{\\%s}{%s}' % (k, v) for k, v in m.items()]
    (ROOT / 'results/structure_numbers.tex').write_text('\n'.join(lines) + '\n')
    return m




def main():
    A613 = json.loads((ROOT / 'data/campaigns/eigenframe_C613.json').read_text())
    A1301 = json.loads((ROOT / 'data/campaigns/eigenframe_C1301.json').read_text())
    Bz = json.loads((ROOT / 'data/burgers/burgers.json').read_text())
    fig_eigenframe(A613, 'fig3_eigenframe_C613'); fig_eigenframe(A1301, 'fig_eigenframe_C1301')
    fig_burgers(Bz, A613, A1301)
    macros(A613, A1301, Bz)


if __name__ == '__main__':
    main()
