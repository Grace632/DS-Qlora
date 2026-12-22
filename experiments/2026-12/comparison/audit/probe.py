import sys,os
sys.path.insert(0,os.path.abspath('src'))
import train,torch
class Investigate(train.VerifyUpdates):
    def check(self,tag):
        matches=torch.stack([torch.eq(p.detach().view(torch.uint8).flatten()[:128],v).all() for _,p,v in self.base_samples]).tolist()
        diffs=[x for x,ok in zip(self.base_samples,matches) if not ok]
        print('BYTECHECK',tag,len(diffs),'unfrozen',sum(p.requires_grad or p.grad is not None for _,p in self.base),flush=True)
        for n,p,v in diffs[:4]:
            b=p.detach().view(torch.uint8).flatten()[:128]
            idx=torch.where(b!=v)[0]
            print(n,p.shape,p.dtype,idx[:8].tolist(),v[idx][:8].tolist(),b[idx][:8].tolist(),flush=True)
    def on_step_end(self,*a,**kw):
        super().on_step_end(*a,**kw)
        if self.steps in [1,10]:self.check(self.steps)
    def on_evaluate(self,*a,**kw):self.check('eval')
    def on_save(self,*a,**kw):self.check('save')
    def on_train_end(self,*a,**kw):
        self.check('end')
        super().on_train_end(*a,**kw)
train.VerifyUpdates=Investigate
train.main()
