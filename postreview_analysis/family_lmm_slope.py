"""Post-review analysis: spread ~ pft + (1 + pft | family), statsmodels MixedLM, ML and REML."""
import warnings
import pandas as pd
import statsmodels.formula.api as smf
warnings.simplefilter("ignore")
d = pd.read_csv("postreview_analysis/models.csv")
print("n=%d families=%d" % (len(d), d.family.nunique()))
for reml in (True, False):
    for label, re_f in [("(1|family)", "1"), ("(1+pft|family)", "~pft")]:
        m = smf.mixedlm("spread ~ pft", d, groups=d["family"], re_formula=re_f if re_f != "1" else None)
        r = m.fit(reml=reml, method=["lbfgs", "powell", "nm"])
        ci = r.conf_int().loc["pft"]
        print("%s %-15s pft b=%+.1f se=%.1f z=%+.2f p=%.2g CI[%+.0f,%+.0f] conv=%s llf=%.2f"
              % ("REML" if reml else "ML  ", label, r.params["pft"], r.bse["pft"], r.tvalues["pft"],
                 r.pvalues["pft"], ci[0], ci[1], r.converged, r.llf))
        print("      RE cov:\n" + r.cov_re.round(2).to_string().replace("\n", "\n      "))
# joint model with random slope too
s = d.dropna(subset=["pd_bias"])
r = smf.mixedlm("spread ~ pft + r1 + inertia + pd_bias", s, groups=s["family"], re_formula="~pft").fit(
    reml=True, method=["lbfgs", "powell", "nm"])
print("joint (1+pft|family) n=%d: pft b=%+.1f se=%.1f z=%+.2f p=%.2g conv=%s"
      % (len(s), r.params["pft"], r.bse["pft"], r.tvalues["pft"], r.pvalues["pft"], r.converged))
