import torch
import torch.nn.utils.prune as prune
import models.aux_funs as maf

# train step
def train_step(conf, model, opt, train_loader, verbosity = 1, lambda_scheduler=None, epoch=0, step_csv_path=None, step_csv_columns=None, step_logger=None, step_log_state=None):
    model.train()
    acc = 0
    tot_loss = 0.0
    tot_steps = 0

    # #step logger state initialization
    # if step_logger is not None and step_log_state is None:
    #     step_log_state={'loss_sum':0.0, 'correct':0, 'samples':0, 'batches':0}

    for batch_idx, (x, y) in enumerate(train_loader):
        # get batch data
        x, y = x.to(conf.device), y.to(conf.device)
        opt.zero_grad()
        logits = model(x)
        loss = conf.loss(logits, y)

        if hasattr(conf,"weight_reg"):
            loss += conf.weight_reg(model)
                
        loss.backward()
        opt.step()

        # update lambda on each optimization step using the current model sparsity
        # actualiza por step
        if lambda_scheduler is not None:
            sparse = 1.0 - maf.net_sparsity(model)
            lambda_scheduler(sparse, verbosity=0)
        
        # for classification tasks we want to evaluate the accuracy
        batch_correct = 0

        if conf.eval_acc:
            batch_correct = (logits.max(1)[1] == y).sum().item()
            acc += batch_correct

        batch_loss = loss.item() #loss por batch
        
        tot_loss += batch_loss
        tot_steps += y.shape[0]

        # step logger
        if step_logger is not None:
            global_step = epoch * len(train_loader) + batch_idx + 1

            step_log_state['loss_sum'] += batch_loss 
            step_log_state['correct'] += batch_correct
            step_log_state['samples'] += y.shape[0]
            step_log_state['batches'] += 1

            if global_step % conf.log_every_steps == 0:
                step_mean_loss = step_log_state['loss_sum'] / step_log_state['batches']
                step_acc = step_log_state['correct'] / step_log_state['samples'] 

                
                net_sparse = 1.0 - maf.net_sparsity(model)
                conv_weight_sparse = maf.conv_weight_sparsity(model)
                linear_weight_sparse = 1 - maf.linear_sparsity(model)

                lambda_conv = float(opt.param_groups[0]['reg'].mu)
                lambda_linear = float(opt.param_groups[1]['reg'].mu)

                crossings = (lambda_scheduler.crossing if lambda_scheduler is not None else 0)
                current_lr = opt.param_groups[0]['lr']  

                step_data = {
                    'global_step': global_step,
                    'epoch': epoch,
                    'train_mean_loss': step_mean_loss,
                    'train_acc': step_acc,
                    'net_sparse': net_sparse,
                    'conv_weight_sparse': conv_weight_sparse,
                    'linear_weight_sparse': linear_weight_sparse,
                    'lambda_conv': lambda_conv,
                    'lambda_linear': lambda_linear,
                    'crossings': crossings,
                    'lr': current_lr
                }

                step_logger(step_csv_path, step_csv_columns, step_data)

                # reset state
                step_log_state['loss_sum'] = 0.0
                step_log_state['correct'] = 0
                step_log_state['samples'] = 0
                step_log_state['batches'] = 0

    # mean loss across all batches
    mean_loss = tot_loss / len(train_loader)

    # print the current accuracy and loss
    if verbosity > 0: 
        print(50*"-")
        print('Train Accuracy:', acc/tot_steps)
        print('Train Loss:', tot_loss)
        print('Mean Train Loss:', mean_loss)
    return {'loss':tot_loss, 'acc':acc/tot_steps, 'mean_loss':mean_loss}




# validation step
def validation_step(conf, model, opt, validation_loader, verbosity = 1):
    model.eval() #lo agrege yo
    acc = 0.0
    loss = 0.0
    tot_steps = 0
    mean_loss = 0.0
    # -------------------------------------------------------------------------
    # evaluate on validation set
    if not validation_loader is None:
        with torch.no_grad(): #lo agrege yo
            for batch_idx, (x, y) in enumerate(validation_loader):
                # get batch data
                x, y = x.to(conf.device), y.to(conf.device)

                 # evaluate model on batch
                logits = model(x)

                # Get classification loss
                c_loss = conf.loss(logits, y)
                
                if conf.eval_acc:
                    acc += (logits.max(1)[1] == y).sum().item()
                loss += c_loss.item()
                tot_steps += y.shape[0]
            tot_acc = acc/tot_steps

            # mean loss across all batches
            mean_loss = loss/len(validation_loader)

    else:
        tot_acc = 0.0
            
    # ------------------------------------------------------------------------
    # evaluate sparsity
    # the original repo metrics are density-based (non-zero / total),
    # but the adaptive update in the paper uses sparsity s = 1 - density.
    conv_sparse = maf.conv_sparsity(model) #density de los kernels
    linear_sparse = maf.linear_sparsity(model) #en realidad es la density
    net_density = maf.net_sparsity(model)
    net_sparse = 1.0 - net_density
    node_sparse = maf.node_sparsity(model) #debo de checar si esto es necesario
    conv_weight_sparse = maf.conv_weight_sparsity(model) #esto es la sparsity de los pesos de las convoluciones, no de los kernels
    linear_weight_sparse = 1-linear_sparse #esto es la sparsity de los pesos de las lineales
    # ------------------------------------------------------------------------
    # Eq. 5: esto es la ecuacion del paper sin pero tomando la sparsity y no la density
    # Here the value passed to the scheduler and to the tolerance check is the paper sparsity,
    # not the raw repo density.
    in_tolerance = abs(net_sparse - conf.target_sparse) <= conf.zeta
    
    # ------------------------------------------------------------------------
    # evaluate regularizers of opt and append to history
    reg_eval = getattr(opt, "evaluate_reg", None)
    if callable(reg_eval):
        reg_vals = opt.evaluate_reg()
    else:
        reg_vals = []
         
    # print values
    if verbosity > 0: 
        print(50*"-")
        print('Validation Accuracy:', tot_acc)
        print('Validation Loss:', loss)
        print('Mean Validation Loss:', mean_loss)
        print('Non-zero kernels:', conv_sparse)
        print('Sparsity Conv weights:', conv_weight_sparse)
        print('Linear density:', linear_sparse) #aqui estaba originalmente como sparsity, pero lo cambie a density para que sea consistente 
        print('Sparsity Linear weights:', linear_weight_sparse)
        print('Overall density:', net_density)
        print('Overall sparsity:', net_sparse)
        print('Node sparsity:', node_sparse)
        # Anadimos la impresion de la tolerancia de sparsity
        print('Within target sparsity tolerance:', in_tolerance)
        
        print('Regularization values per group (sum):', reg_vals)
    return {'loss':loss, 'mean_loss':mean_loss, 'acc':tot_acc, 'conv_sparse':conv_sparse, 'linear_sparse':linear_sparse,
            'net_density':net_density, 'net_sparse':net_sparse,
            'reg_vals':reg_vals,'node_sparse':node_sparse,'in_tolerance':in_tolerance, 'conv_weight_sparse':conv_weight_sparse, 'linear_weight_sparse':linear_weight_sparse} #aqui agrgamos todo lo que se necesita para el scheduler y la tolerancia de sparsity




# test step
def test(conf, model, test_loader, verbosity=1):
    model.eval()
    acc = 0
    tot_steps = 0
    loss = 0
    
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(test_loader):
            # get batch data
            x, y = x.to(conf.device), y.to(conf.device)
            # evaluate
            pred = model(x)
            if conf.eval_acc:
                acc += (pred.max(1)[1] == y).sum().item()
            
            c_loss = conf.loss(pred, y)
            loss += c_loss.item()
            
            tot_steps += y.shape[0]
    
    # mean loss across all batches
    mean_loss = loss / len(test_loader)

    # print accuracy
    if verbosity > 0:
        print(50*"-")
        print('Test Accuracy:', acc/tot_steps)
        print('Test Loss:', loss)
        print('Mean Test Loss:', mean_loss)
    return {'acc':acc/tot_steps, 'loss':loss, 'mean_loss':mean_loss}

# ------------------------------------------------------------------------
# Pruning step
def prune_step(model, a1 = 0.01, a2 = 0.01, conv_group=True):
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d) and conv_group:
            prune.ln_structured(module, name='weight', amount=a1,n=2,dim=0)
            prune.ln_structured(module, name='weight', amount=a1,n=2,dim=1)
            
            #prune.remove(module, name='weight')
        elif isinstance(module, torch.nn.Linear) or isinstance(module, torch.nn.Conv2d):
            prune.l1_unstructured(module, name='weight', amount=a2)
            
            #prune.remove(module, name='weight')
            
        
            


class best_model:
    '''saves the best model'''
    def __init__(self, best_model=None, gamma = 0.0, goal_acc = 0.0):
        # stores best seen score and model
        self.best_score = 0.0
        
        # if specified, a copy of the model gets saved into this variable
        self.best_model = best_model

        # epoch and validation accuracy at which the best model was stored
        # (None means the model was never updated)
        self.best_epoch = None
        self.best_val_acc = None

        # score function
        def score_fun(train_acc, test_acc):
            return gamma * train_acc + (1-gamma) * test_acc + (train_acc > goal_acc)
        self.score_fun = score_fun
        
    
    def __call__(self, train_acc, val_acc, model=None, epoch=None):
        '''returns True if the best model was updated, False otherwise'''
        # evaluate score
        score = self.score_fun(train_acc, val_acc)
        if score >= self.best_score:
            self.best_score = score
            self.best_epoch = epoch
            self.best_val_acc = val_acc
            # store model
            if self.best_model is not None:
                self.best_model.load_state_dict(model.state_dict())
            return True
        return False