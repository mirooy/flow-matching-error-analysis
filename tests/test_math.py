import itertools
import math
import unittest
import numpy as np
import torch
from scipy.integrate import solve_ivp
from fmdynamics.core import (spd_power, gaussian_ot_matrix, gaussian_ot_field,
    independent_gaussian, couple_exact, conditional_path, acceleration,
    acceleration_fd, integrate_fixed, sliced_w2)

D = torch.float64

class MathematicalChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        torch.set_num_threads(1)
        self.c0 = torch.tensor([[2., .6], [.6, 1.]], dtype=D)
        self.c1 = torch.tensor([[.7, -.2], [-.2, 3.]], dtype=D)
        self.m0 = torch.tensor([-.3, .1], dtype=D)
        self.m1 = torch.tensor([1., -.7], dtype=D)

    def test_noncommuting_gaussian_ot_pushforward(self):
        self.assertGreater(torch.linalg.norm(self.c0 @ self.c1 - self.c1 @ self.c0), .1)
        a = gaussian_ot_matrix(self.c0, self.c1)
        torch.testing.assert_close(a @ self.c0 @ a.T, self.c1, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(a, a.T, atol=1e-12, rtol=1e-12)
        self.assertTrue(torch.all(torch.linalg.eigvalsh(a) > 0))

    def test_isotropic_gaussian_ot(self):
        a = gaussian_ot_matrix(torch.eye(2, dtype=D)*4, torch.eye(2, dtype=D)*9)
        torch.testing.assert_close(a, torch.eye(2, dtype=D)*1.5)
        with self.assertRaises(ValueError):
            spd_power(torch.diag(torch.tensor([1., -1.])), .5)

    def test_gaussian_ot_zero_acceleration_and_endpoint(self):
        a = gaussian_ot_matrix(self.c0, self.c1)
        field = lambda t, x: gaussian_ot_field(t, x, self.m0, self.m1, a)
        x = torch.randn(12, 2, dtype=D)
        acc = acceleration(field, x.new_tensor(.37), x)
        torch.testing.assert_close(acc, torch.zeros_like(acc), atol=1e-12, rtol=0)
        path, _ = integrate_fixed(field, x, 1)
        target = self.m1 + (x-self.m0) @ a.T
        torch.testing.assert_close(path[-1], target, atol=1e-12, rtol=1e-12)

    def test_gaussian_conditional_covariance_via_joint_transform(self):
        # Independently form Cov([Xt,U]) from the joint endpoint covariance.
        t = .37
        eye = torch.eye(2, dtype=D)
        transform = torch.cat([torch.cat([(1-t)*eye, t*eye],1), torch.cat([-eye,eye],1)],0)
        joint = transform @ torch.block_diag(self.c0,self.c1) @ transform.T
        schur = joint[2:,2:] - joint[2:,:2] @ torch.linalg.solve(joint[:2,:2],joint[:2,2:])
        _, actual = independent_gaussian(t, self.m0[None], self.m0,self.m1,self.c0,self.c1)
        torch.testing.assert_close(actual, schur)

    def test_independent_gaussian_marginal_covariance_ode(self):
        # Integrate mean and linear flow matrix, not samples, to verify endpoint law.
        def rhs(t, state):
            mean = torch.from_numpy(state[:2][None].copy())
            vel, _ = independent_gaussian(t,mean,self.m0,self.m1,self.c0,self.c1)
            ct = (1-t)**2*self.c0+t*t*self.c1
            gain = torch.linalg.solve(ct,(t*self.c1-(1-t)*self.c0).T).T.numpy()
            return np.r_[vel.numpy().ravel(), (gain @ state[2:].reshape(2,2)).ravel()]
        sol=solve_ivp(rhs,(0,1),np.r_[self.m0.numpy(),np.eye(2).ravel()],method='DOP853',rtol=1e-11,atol=1e-13)
        self.assertTrue(sol.success)
        end=sol.y[:,-1]; f=end[2:].reshape(2,2)
        np.testing.assert_allclose(end[:2],self.m1.numpy(),atol=1e-10)
        np.testing.assert_allclose(f @ self.c0.numpy() @ f.T,self.c1.numpy(),atol=1e-9)

    def test_variance_decomposition_monte_carlo(self):
        n=150000; t=.37
        x0=torch.randn(n,2,dtype=D) @ torch.linalg.cholesky(self.c0).T+self.m0
        x1=torch.randn(n,2,dtype=D) @ torch.linalg.cholesky(self.c1).T+self.m1
        xt,u=conditional_path(x0,x1,torch.tensor(t,dtype=D))
        mean,cov=independent_gaussian(t,xt,self.m0,self.m1,self.c0,self.c1)
        pred=mean+torch.tensor([.4,-.2],dtype=D)
        loss=((pred-u)**2).sum(1).mean()
        rhs=((pred-mean)**2).sum(1).mean()+torch.trace(cov)
        self.assertLess(abs(float(loss-rhs)), .04)
        torch.testing.assert_close((u-mean).T @ (u-mean)/n,cov,atol=.03,rtol=.02)

    def test_assignment_optimality_and_marginals(self):
        x0=torch.randn(5,2,dtype=D); x1=torch.randn(5,2,dtype=D)
        left,right=couple_exact(x0,x1)
        brute=min(float(((x0-x1[list(p)])**2).sum()) for p in itertools.permutations(range(5)))
        self.assertAlmostEqual(float(((left-right)**2).sum()),brute,places=12)
        self.assertEqual(sorted(map(tuple,right.tolist())),sorted(map(tuple,x1.tolist())))
        torch.testing.assert_close(left,x0)

    def test_assignment_single_and_invalid(self):
        x=torch.zeros(1,2,dtype=D); y=torch.ones_like(x)
        a,b=couple_exact(x,y); torch.testing.assert_close(a,x);torch.testing.assert_close(b,y)
        with self.assertRaises(ValueError): couple_exact(x,y.repeat(2,1))

    def test_conditional_path_and_smoothed_endpoints(self):
        x0=torch.randn(4,2,dtype=D); x1=torch.randn_like(x0); eps=torch.randn_like(x0)
        for t,end in [(0.,x0),(1.,x1)]:
            x,u=conditional_path(x0,x1,x0.new_tensor(t),sigma=.1,noise=eps)
            torch.testing.assert_close(x,end+.1*eps)
            torch.testing.assert_close(u,x1-x0)
        with self.assertRaises(ValueError): conditional_path(x0,x1,x0.new_tensor(2.))

    def test_acceleration_polynomial_value_and_parameter_gradient(self):
        theta=torch.tensor(.7,dtype=D,requires_grad=True)
        t=torch.tensor(.3,dtype=D); x=torch.randn(7,2,dtype=D)
        field=lambda t,x: theta*x+t*t
        actual=acceleration(field,t,x)
        expected=2*t+theta*(theta*x+t*t)
        torch.testing.assert_close(actual,expected)
        grad=torch.autograd.grad(actual.square().mean(),theta)[0]
        analytic=(2*expected*(2*theta*x+t*t)).mean()
        torch.testing.assert_close(grad,analytic)

    def test_fd_value_and_gradient_converge(self):
        theta=torch.tensor(.7,dtype=D,requires_grad=True);t=torch.tensor(.3,dtype=D);x=torch.randn(7,2,dtype=D)
        field=lambda t,x:theta*x+t*t
        exact=acceleration(field,t,x);g0=torch.autograd.grad(exact.square().mean(),theta)[0]
        vals=[];grads=[]
        for eps in [1e-2,1e-3,1e-4]:
            fd=acceleration_fd(field,t,x,eps)
            grads.append(abs(float(torch.autograd.grad(fd.square().mean(),theta)[0]-g0)))
            vals.append(float(torch.linalg.norm(fd-exact)))
        self.assertLess(vals[-1], vals[0]*.011)
        self.assertLess(grads[-1],grads[0]*.011)
        with self.assertRaises(ValueError):acceleration_fd(field,t,x,1.)

    def test_neural_jvp_gradient_matches_parameter_difference(self):
        net=torch.nn.Sequential(torch.nn.Linear(3,8),torch.nn.Tanh(),torch.nn.Linear(8,2)).double()
        x=torch.randn(4,2,dtype=D);t=torch.rand(4,1,dtype=D)
        field=lambda t,x:net(torch.cat([x,t],1))
        loss=acceleration(field,t,x).square().mean()
        p=net[0].weight
        grad=torch.autograd.grad(loss,p)[0][0,0].item()
        initial=p[0,0].item();h=1e-5
        def value(offset):
            with torch.no_grad():p[0,0]=initial+offset
            return acceleration(field,t,x).square().mean().item()
        plus=value(h);minus=value(-h)
        with torch.no_grad():p[0,0]=initial
        self.assertAlmostEqual(grad,(plus-minus)/(2*h),places=8)

    def test_straight_path_counterexample(self):
        x=torch.tensor([[.2,-.1]],dtype=D);d=torch.tensor([[1.,2.]],dtype=D);alpha=.6
        for n in [1,2,4,16,64]:
            field=lambda t,x:(1-alpha+2*alpha*t)*d.expand_as(x)
            p,nfe=integrate_fixed(field,x,n)
            torch.testing.assert_close(p[-1],x+(1-alpha/n)*d,atol=1e-12,rtol=0)
            self.assertEqual(nfe,n)
            h,nfe=integrate_fixed(field,x,n,'heun')
            torch.testing.assert_close(h[-1],x+d,atol=1e-12,rtol=0)
            self.assertEqual(nfe,2*n)

    def test_solver_orders_and_reference_convergence(self):
        x=torch.ones(1,1,dtype=D); field=lambda t,x:x
        for method,expected in [('euler',1),('heun',2)]:
            errors=[abs(float(integrate_fixed(field,x,n,method)[0][-1])-math.e) for n in [32,64,128]]
            order=np.log2(errors[-2]/errors[-1])
            self.assertLess(abs(order-expected),.03)
        a=solve_ivp(lambda t,x:x,(0,1),[1.],method='DOP853',rtol=1e-8,atol=1e-10,max_step=.2)
        b=solve_ivp(lambda t,x:x,(0,1),[1.],method='DOP853',rtol=1e-10,atol=1e-12,max_step=.1)
        self.assertLess(abs(a.y[0,-1]-b.y[0,-1]),1e-9)
        self.assertLess(abs(b.y[0,-1]-math.e),1e-11)

    def test_sliced_w2_analytic_translation(self):
        x=torch.randn(32,2,dtype=D); shift=torch.tensor([3.,4.],dtype=D)
        dirs=torch.eye(2,dtype=D)
        self.assertAlmostEqual(float(sliced_w2(x,x+shift,dirs)),math.sqrt(12.5),places=12)
        self.assertEqual(float(sliced_w2(x,x.flip(0),dirs)),0.)

if __name__=='__main__':unittest.main()
