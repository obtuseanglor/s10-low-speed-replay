"""Validate paired trials and print comparisons. No claim of physical validation."""
import sys, csv
import numpy as np

def summary(file):
    pairs={}
    with open(file) as f:
        for row in csv.DictReader(f):
            key=(row['case'],int(row['axis']),float(row['cmd']))
            record=pairs.setdefault(key,{})
            assert row['controller'] not in record
            record[row['controller']]=np.array([float(x) for x in list(row.values())[4:]])
    print('test axis cmd | dx dy yaw | RMS² ratio peak ratio joints_higher_rms max_rms | baseline → test')
    count=correct=cheaper=0
    for (name,a,v),trial in pairs.items():
        stock=trial['stock']
        new=trial['candidate']
        assert np.isfinite(stock).all() and np.isfinite(new).all()
        assert np.isclose(np.mean(new[12:]**2),new[6])
        if v>0:
            count+=1
            correct+=int(new[a]>0)
            cheaper+=int(new[6]<stock[6])
        print(f'{name:12} {a} {v:+.2f} | {new[0]:+.3f} {new[1]:+.3f} {new[2]:+.3f} | '
              f'{new[6]/stock[6]:.2f} {new[8]/stock[8]:.2f} {sum(new[12:]>stock[12:]):2d} '
              f'{max(stock[12:]):.2f} → {max(new[12:]):.2f}')
    print(f'positive commands {count}, right sign {correct}, lower aggregate torque MSE {cheaper}')
if __name__=='__main__':summary(sys.argv[1])
