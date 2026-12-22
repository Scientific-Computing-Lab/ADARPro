/* Sorted high to low, exact tie blocks. Each weight is the multiplicity of
   the whole duplex in the shared resample. Output order is defined in fit.py. */
#include <stdint.h>
void evaluate(int n, int draws, int pairs, const int32_t *weights, const int32_t *ix,
              const int32_t *y, const int32_t *call, const int32_t *end,
              const double *err2, double *out) {
    for (int d=0; d<draws; ++d) {
        const int32_t *w=weights+d*pairs;
        double pos=0,neg=0,area=0,ap=0,tp=0,calls=0,bs=0,a=0,b=0;
        for(int j=0;j<n;++j) {
            int m=w[ix[j]], p=m*y[j];
            a+=p;
            b+=m-p;
            tp+=p*call[j];
            calls+=m*call[j];
            bs+=m*err2[j];
            if(end[j]) {
                area+=b*(pos+0.5*a);
                pos+=a; neg+=b;
                if(a>0) ap+=a*pos/(pos+neg);
                a=0; b=0;
            }
        }
        out[4*d]=area/(pos*neg);
        out[4*d+1]=2*tp/(pos+calls);
        out[4*d+2]=ap/pos;
        out[4*d+3]=bs/(pos+neg);
    }
}
