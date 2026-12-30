"""Report 12-sec aggregate comparisons; include worse outcomes."""
import csv,sys
import numpy as np

def compare(filename):
    with open(filename) as f:
        records=list(csv.DictReader(f))
    by_id={(int(r['case']),float(r['cmd']),int(r['secs']),r['mode']):r for r in records}
    assert len(by_id)==len(records)==144
    for sign in [1,-1]:
        for sec in [3,7,12]:
            def matrix(mode):
                entries=[by_id[c,.05*sign,sec,mode] for c in range(8)]
                cols=['yaw','dy','range','zsd','peak','mse']+[k for k in entries[0] if k.startswith('rms_')]
                return np.array([[float(r[k]) for k in cols] for r in entries])
            a,b,ref=map(matrix,['v3','v5','stock'])
            print('cmd',sign*.05,'seconds',sec,'correct sign',sum(sign*b[:,0]>0))
            if sec!=12:continue
            print('medians yaw, abs lateral, yaw range, zsd, peak torque, mse:')
            for row in [a,b,ref]:
                print(np.median(abs(row[:,:6]),axis=0).round(5))
            for key,x,y in [('yaw error',abs(b[:,0]-sign*.05*sec),abs(a[:,0]-sign*.05*sec)),
                            ('lateral',abs(b[:,1]),abs(a[:,1])),('range',b[:,2],a[:,2]),('z sd',b[:,3],a[:,3]),
                            ('peak',b[:,4],a[:,4]),('mse',b[:,5],a[:,5])]:
                print('decreased',key,sum(x<y))
            print('max joints above stock RMS',np.max(np.sum(b[:,6:]>ref[:,6:],axis=1)))
            print('worst peak/stock',np.max(b[:,4]/ref[:,4]))
if __name__=='__main__':compare(sys.argv[1])
