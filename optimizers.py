import torch
import math
import regularizers as reg

class LinBreg(torch.optim.Optimizer):
    def __init__(self,params,lr=1e-3,reg=reg.reg_none(), delta=1.0, momentum=0.0, weight_decay=0.0):
        if lr < 0.0:
            raise ValueError("Invalid learning rate")

        if weight_decay < 0.0:
            raise ValueError("Invalid weight_decay value")
            
        defaults = dict(lr=lr, reg=reg, delta=delta, momentum=momentum, weight_decay=weight_decay)
        super(LinBreg, self).__init__(params, defaults)
        
    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            delta = group['delta']
            # define regularizer for this group
            reg = group['reg'] 
            step_size = group['lr']
            momentum = group['momentum']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                # get grad and state
                grad = p.grad.data
                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    # get prox
                    # initialize subgradients
                    state['sub_grad'] = self.initialize_sub_grad(p,reg, delta)
                    state['momentum_buffer'] = None
                # -------------------------------------------------------------
                # update scheme
                # -------------------------------------------------------------
                # get the current sub gradient
                sub_grad = state['sub_grad']

                # weight decay (before momentum)
                if weight_decay != 0.0:
                    grad = grad.add(p.data, alpha=weight_decay)

                # update on the subgradient
                if momentum > 0.0: # with momentum
                    mom_buff = state['momentum_buffer']
                    if state['momentum_buffer'] is None:
                        mom_buff = torch.zeros_like(grad)
 
                    mom_buff.mul_(momentum)
                    mom_buff.add_((1-momentum)*step_size*grad) 
                    state['momentum_buffer'] = mom_buff
                    #update subgrad
                    sub_grad.add_(-mom_buff)
                                                            
                else: # no momentum
                    sub_grad.add_(-step_size * grad)
                # update step for parameters
                p.data = reg.prox(delta * sub_grad, delta)
        
    def initialize_sub_grad(self,p, reg, delta):
        p_init = p.data.clone()
        return 1/delta * p_init + reg.sub_grad(p_init)
    
    @torch.no_grad()
    def evaluate_reg(self):
        reg_vals = []
        for group in self.param_groups:
            group_reg_val = 0.0
            delta = group['delta']
            
            # define regularizer for this group
            reg = group['reg']
            
            # evaluate the reguarizer for each parametr in group
            for p in group['params']:
                group_reg_val += reg(p)
                
            # append the group reg val
            reg_vals.append(group_reg_val)
            
        return reg_vals
                
        
    
# ------------------------------------------------------------------------------------------------------    
class ProxSGD(torch.optim.Optimizer):
    def __init__(self,params,lr=1e-3,reg=reg.reg_none()):
        if lr < 0.0:
            raise ValueError("Invalid learning rate")
            
        defaults = dict(lr=lr, reg=reg)
        super(ProxSGD, self).__init__(params, defaults)
        
    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            # define regularizer for this group
            reg = group['reg'] 
            step_size = group['lr']
            for p in group['params']:
                if p.grad is None:
                    continue
                # get grad and state
                grad = p.grad.data
                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    
                # -------------------------------------------------------------
                # update scheme
                # -------------------------------------------------------------               
                # gradient steps
                p.data.add_(-step_size * grad)
                # proximal step
                p.data = reg.prox(p.data, step_size)
                
    @torch.no_grad()
    def evaluate_reg(self):
        reg_vals = []
        for group in self.param_groups:
            group_reg_val = 0.0
            # define regularizer for this group
            reg = group['reg']
            
            # evaluate the reguarizer for each parametr in group
            for p in group['params']:
                group_reg_val += reg(p)
                
            # append the group reg val
            reg_vals.append(group_reg_val)
            
        return reg_vals
                   
# ------------------------------------------------------------------------------------------------------           
class AdaBreg(torch.optim.Optimizer):
    def __init__(self,params,lr=1e-3,reg=reg.reg_none(), delta=1.0, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        if lr < 0.0:
            raise ValueError("Invalid learning rate")
            
        defaults = dict(lr=lr, reg=reg, delta=delta, betas=betas, eps=eps, weight_decay=weight_decay)
        super(AdaBreg, self).__init__(params, defaults)
        
    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            delta = group['delta']
            # get regularizer for this group
            reg = group['reg']
            # get parameters for adam
            lr = group['lr']
            beta1, beta2 = group['betas']
            eps = group['eps']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                # get grad and state
                grad = p.grad.data
                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    # get prox
                    # initialize subgradients
                    state['sub_grad'] = self.initialize_sub_grad(p,reg, delta)
                    state['exp_avg'] = torch.zeros_like(state['sub_grad'])
                    state['exp_avg_sq'] = torch.zeros_like(state['sub_grad'])
                # -------------------------------------------------------------
                # update scheme
                # -------------------------------------------------------------
                # update step
                state['step'] += 1
                step = state['step']
                # get the current sub gradient and averages
                sub_grad = state['sub_grad']
                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                
                # define bias correction factors
                bias_correction1 = 1 - beta1 ** step
                bias_correction2 = 1 - beta2 ** step

                # Decay the first and second moment running average coefficient
                # momentun calculation
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # denominator in the fraction
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                
                # step size in adam update
                step_size = lr / bias_correction1
                
                # update subgrad
                sub_grad.addcdiv_(exp_avg, denom, value=-step_size)

                #weight decay (after momentum)
                if weight_decay != 0:
                    sub_grad.add_(p.data, alpha=-lr * weight_decay)

                # update step for parameters
                p.data = reg.prox(delta * sub_grad, delta)
        
    def initialize_sub_grad(self,p, reg, delta):
        p_init = p.data.clone()
        return 1/delta * p_init + reg.sub_grad(p_init)
    
    @torch.no_grad()
    def evaluate_reg(self):
        reg_vals = []
        for group in self.param_groups:
            group_reg_val = 0.0
            delta = group['delta']
            
            # define regularizer for this group
            reg = group['reg']
            
            # evaluate the reguarizer for each parametr in group
            for p in group['params']:
                group_reg_val += reg(p)
                
            # append the group reg val
            reg_vals.append(group_reg_val)
            
        return reg_vals
    
    
class lamda_scheduler:
    '''scheduler for the regularization parameter'''
    #aqui añadimos el alpha multiplicativo y la frecuencia de actualizacion
    #pusimos el index = none porque no queremos que el scheduler solo actualice un grupo de parametros, sino todos los grupos que tengan regularizacion
    def __init__(self, opt,idx=None, warmup = 0, alpha = 0.05, f = 1, cooldown=0, target_sparse=1.0, reg_param ="mu", tolerance=0.0):
        self.opt = opt
        self.idx = idx
        self.group = opt.param_groups[idx] if idx is not None and 0 <= idx < len(opt.param_groups) else None
        
        # warm up
        self.warmup = warmup
        
        # multiplicative update factor
        self.alpha = alpha
        
        # update frequency
        self.frequency = f
        # step counter es el contador de actualizaciones de lambda
        self.step = 0 
        
        # cooldown
        self.cooldown_val = cooldown
        self.cooldown = cooldown
        
        # target
        self.target_sparse = target_sparse
        self.reg_param = reg_param
        self.tolerance = tolerance

        #signed gap 
        self.crossing = 0
        self.epsilon_prev = None

        #alpha debe estar entre 0 y 1
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0,1)")  

        #solo es una comprobacion no es estrictamente necesario
        if self.frequency < 1:
            raise ValueError("frequency must be >= 1")  

    def _regularized_groups(self):
        #recorremos todos los grupos de parametros del optimizador y devolvemos aquellos que tengan un regularizador y que tengan el atributo reg_param
        for group in self.opt.param_groups:
            if 'reg' in group and hasattr(group['reg'], self.reg_param):
                yield group
         
    def __call__(self, sparse, verbosity = 1):
    
        # check if we are still in the warm up phase
        if self.warmup > 0:
            self.warmup -= 1
        elif self.warmup == 0:
            self.warmup = -1
        else:
            # cooldown es un contador que nos dice cuantas iteraciones faltan para poder actualizar lambda de nuevo, si cooldown_val > 0 significa que aun no podemos actualizar lambda, si cooldown_val == 0 significa que ya podemos actualizar lambda
            if self.cooldown_val > 0:
                self.cooldown_val -= 1 
            else: # cooldown is over, time to update and reset cooldown
                self.cooldown_val = self.cooldown
                self.step += 1

                # update only every f steps
                # esta es la parte condicional de la actualizacion de lamda (como esta en la equation 6)
                # implementacion de la equation 6 del paper 
                if self.step % self.frequency == 0:
                    #signed gap implementation
                    epsilon = self.target_sparse - sparse
                    
                    #detect crossing of the target sparsity
                    if self.epsilon_prev is not None:
                        if epsilon * self.epsilon_prev < 0: #como en el alg.1 checa si ambos errores tienen diferente signo entonces aumenta el contador sino se queda igual
                            self.crossing += 1
                    
                    self.epsilon_prev = epsilon

                    # # tolerancia de actualizacion de lambda
                    # if abs(epsilon) <= self.tolerance:
                    #     if verbosity > 0:
                    #         print('Lambda update skipped inside tolerance band:', epsilon)
                    #     return

                    multiplier = 1.0 + (self.alpha ** self.crossing) * abs(epsilon)

                    #recorre los grupos permitiendo actualizar ambos regularizadores
                    #obtiene el regularizador y el valor actual de lambda
                    for group in self._regularized_groups():
                        reg = group['reg']
                        current_lambda = getattr(reg, self.reg_param)

                        #aplicamos la potencia sgn(epsilon) mediante multiplicacion o division segun el signo de epsilon
                        #implementamos multiplier ^{1}
                        if epsilon > 0:
                            new_lambda = current_lambda * multiplier
                        #implementamos multiplier ^{-1}
                        elif epsilon < 0:
                            new_lambda = current_lambda / multiplier
                        else:
                            new_lambda = current_lambda

                        # ensure that lamda is non-negative
                        new_lambda = max(new_lambda, 0.0)
                        # set the new value of lamda in the regularizer object
                        setattr(reg, self.reg_param, new_lambda)

                        # reset subgradients after lambda change
                        #aqui lo que modificamos es que ahora reseteamos los subgradientes de todos los parametros del grupo, no solo del parametro idx
                        # delta = group.get('delta', 1.0) #busca el parametro delta en el grupo
                        # for p in group['params']:
                        #     state = self.opt.state.get(p) #obtener el estado del optimizador para el parametro p
                        #     if state is None:
                        #         continue
                        #     if 'sub_grad' in state and hasattr(self.opt, 'initialize_sub_grad'): #checar que se puede reinicializar
                        #         state['sub_grad'] = self.opt.initialize_sub_grad(p, reg, delta) #reinicializar la subgrad

                    if verbosity > 0:
                        vals = [getattr(g['reg'], self.reg_param) for g in self._regularized_groups()]
                        print('Lamda values were set to:', vals, ', cooldown on:',self.cooldown_val)
                        print('signed gap crossings:', self.crossing)
                    
    
