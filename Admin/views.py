from django.shortcuts import render, redirect
from django.contrib import messages
from users.models import UserRegistrationModel

CLASS_NAMES = ['BASOPHIL', 'EOSINOPHIL', 'LYMPHOCYTE', 'MONOCYTE', 'NEUTROPHIL']

def AdminLoginCheck(request):
    if request.method == 'POST':
        usrid = request.POST.get('loginid', '').strip()
        pswd  = request.POST.get('pswd', '').strip()
        if usrid == 'admin' and pswd == 'admin':
            request.session['admin_logged_in'] = True
            return redirect('AdminHome')
        messages.error(request, 'Invalid admin credentials.')
    return render(request, 'AdminLogin.html')


def AdminHome(request):
    if not request.session.get('admin_logged_in'):
        return redirect('AdminLogin')
    total     = UserRegistrationModel.objects.count()
    activated = UserRegistrationModel.objects.filter(status='activated').count()
    waiting   = UserRegistrationModel.objects.filter(status='waiting').count()
    return render(request, 'admins/AdminHome.html', {
        'total': total,
        'activated': activated,
        'waiting': waiting,
        'class_names': CLASS_NAMES,
    })


def RegisterUsersView(request):
    if not request.session.get('admin_logged_in'):
        return redirect('AdminLogin')
    data = UserRegistrationModel.objects.all().order_by('-id')
    return render(request, 'admins/viewregisterusers.html', {'data': data})


def ActivaUsers(request):
    if request.method == 'GET':
        user_id = request.GET.get('uid')
        if user_id:
            UserRegistrationModel.objects.filter(id=user_id).update(status='activated')
            messages.success(request, 'User activated successfully.')
    return redirect('RegisterUsersView')


def DeleteUsers(request):
    if request.method == 'GET':
        user_id = request.GET.get('uid')
        if user_id:
            UserRegistrationModel.objects.filter(id=user_id).delete()
            messages.success(request, 'User deleted successfully.')
    return redirect('RegisterUsersView')


def AdminLogout(request):
    request.session.flush()
    return redirect('AdminLogin')
