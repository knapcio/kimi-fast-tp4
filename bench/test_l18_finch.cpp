#include "../src/l18_finch.h"
#include <cassert>
int main() {
    using namespace kimi::l18;
    for (unsigned m=0;m<=64;++m) {
        assert(allowed_rows(m,false)==(m==4 || m==6 || m==8));
        assert(allowed_rows(m,true)==(m>=1 && m<=8));
        for(unsigned w=1;w<=8;++w) for(unsigned mask=0;mask<256;++mask) {
            bool g=eligible(m,w,mask&1,mask&2,mask&4,mask&8,mask&16,mask&32,mask&64,mask&128);
            assert(g==(mask==27 && w==6 && m>0 && m<=8));
        }
    }
    static_assert((vote & ((1u<<31) | (3u<<29) | 0x1fffu))==0);
}
