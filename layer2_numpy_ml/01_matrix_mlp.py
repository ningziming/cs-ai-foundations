import numpy as np
import time
from sklearn.datasets import make_moons
def forward_and_backward(X,Y,params):
    #forward pass
    Z1 = X @ params['w1']+params['b1']
    A1 = np.tanh(Z1)
    out = A1 @ params['w2'] + params['b2']
    loss = np.mean((out-Y)**2)
    #backward pass
    dout = (out-Y)*2/X.shape[0]
    dw2 = A1.T @ dout
    db2 = np.sum(dout,axis = 0,keepdims =True)
    dA1 = dout @ params['w2'].T
    dZ1 = dA1*(1-A1**2)
    dw1 = X.T @ dZ1
    db1 = np.sum(dZ1,axis = 0,keepdims = True)
    grads = {'w1':dw1,'b1':db1,'w2':dw2,'b2':db2}
    #print({k: v.shape for k,v in grads.items()})
    return loss,grads

def test_grad(X,Y,params):
    eps = 10**-6
    loss , grads = forward_and_backward(X,Y,params)
    for name,param in params.items():
        num_grad = np.zeros_like(param)
        for i in range(param.shape[0]):
            for j in range(param.shape[1]):
                orig = param[i,j]
                param[i,j] = orig +eps
                loss_plus,_ = forward_and_backward(X,Y,params)
                param[i,j] = orig-eps
                loss_minus,_ = forward_and_backward(X,Y,params)
                param[i,j] = orig
                num_grad[i,j] = (loss_plus-loss_minus)/(2*eps)
        err = np.max(np.abs(grads[name]-num_grad))
        print(name,err)
        assert err<1e-7
def init_params():
    w1 = np.random.randn(2,16)*0.1
    w2 = np.random.randn(16,1)*0.1
    b1 = np.zeros((1,16))
    b2 = np.zeros((1,1))
    params = {'w1':w1,'b1':b1,'w2':w2,'b2':b2}
    return params
    



np.random.seed(42)
X = np.random.randn(5,2)
Y = np.random.randn(5,1)

params = init_params()
#print(forward_and_backward(X,Y,params))
test_grad(X,Y,params)
params = init_params()
X_moon,y_moon = make_moons(n_samples = 200,noise = 0.1,random_state = 42)
Y_moon = (2.0*y_moon-1.0).reshape(-1,1)

start = time.perf_counter()
lr = 0.2

for i in range(1000):
    loss,grads = forward_and_backward(X_moon,Y_moon,params)
    params['w1']-=lr*grads['w1']
    params['b1']-=lr*grads['b1']
    params['w2']-=lr*grads['w2']
    params['b2']-=lr*grads['b2']
elapsed_ms = (time.perf_counter()-start)*1000
Z1 = X_moon @ params['w1']+params['b1']
A1 = np.tanh(Z1)
out = A1 @ params['w2'] + params['b2']
loss = np.mean((out-Y_moon)**2)
accuracy_lr = np.mean((out>0)==(Y_moon>0))
print(loss,elapsed_ms,accuracy_lr)

