"""Dev numerical controls independent of sensor data."""
import numpy as np
from s35_integral import integrate
from s35_certificate import lower_bound
def main():
    center=np.zeros(6); L=np.eye(6)
    for t,expected in [(0.,2.),(.25,2.+.25**2/2)]:
        r=integrate(lambda x:2.+t*x[0],[(center,L)]*4,7,1,6)
        assert abs(r["dev_log_bf"]-expected)<.02
    r=integrate(lambda x:0.,[(center,L)]*4,7,1,6)
    assert abs(r["dev_log_bf"])<1e-12
    b=lower_bound(lambda x:25.,[(center,L)]*4,7)
    assert b["dev_exceedances"]==[4]*4 and 0<b["dev_log_bf_lower_bound"]<25
    assert lower_bound(lambda x:-1.,[(center,L)]*4,7)["dev_log_bf_lower_bound"] is None
if __name__=="__main__":main()
